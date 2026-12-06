//! Portable zero-config model & artifact discovery, compact workspace context
//! building, and minimalist interactive slash-command parsing for `crucible` (`V32`).
//!
//! Pure Rust `std` with zero new dependencies and zero hardcoded user paths.

use std::cmp::Reverse;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crucible_runtime::gguf::{GgufFile, GgufValue};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Metadata for a discovered local GGUF model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModel {
    pub path: PathBuf,
    pub arch: String,
    pub file_bytes: u64,
    pub display_name: String,
    pub quant_hint: String,
    pub source: &'static str,
}

impl DiscoveredModel {
    pub fn is_cpu_compatible(&self) -> bool {
        matches!(self.arch.as_str(), "qwen2" | "qwen3")
    }

    pub fn is_gpu_compatible(&self) -> bool {
        matches!(
            self.arch.as_str(),
            "qwen4" | "qwen4exp" | "qwen35" | "qwen3_5" | "qwen35moe"
        )
    }

    /// True for any Qwen GGUF runnable on the zero-GPU `QwenModel` CPU floor (`qwen2`, `qwen3`, `qwen4`, `qwen4exp`, `qwen35`).
    pub fn is_cpu_runnable(&self) -> bool {
        self.is_cpu_compatible() || self.is_gpu_compatible()
    }
}

/// Infer a lowercase quantization hint from a GGUF filename.
pub fn infer_quant_hint(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    for tag in [
        "q4_k", "q5_k", "q6_k", "q8_k", "q8_0", "q5_0", "q5_1", "q4_0", "iq4_nl", "bf16", "f16",
    ] {
        if name.contains(tag) {
            return tag.to_string();
        }
    }
    "unknown".to_string()
}

/// Strip trailing split-shard suffix (`-00001-of-00002`, etc.) from a GGUF file stem.
pub fn clean_model_display_name(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    if let Some(idx) = stem.rfind("-00001-of-") {
        let rest = &stem[idx + "-00001-of-".len()..];
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return stem[..idx].to_string();
        }
    }
    stem.to_string()
}

/// Filter out non-standalone auxiliary GGUFs (vision projectors, draft heads, Engram tables,
/// and secondary split shards `-00002-of-`..`-00099-of-`; primary `-00001-of-` is allowed).
pub fn is_auxiliary_gguf(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.starts_with("mmproj") || name.contains("mmproj") {
        return true;
    }
    if name.starts_with("dflash-")
        || name.starts_with("mtp-")
        || name.starts_with("engram-")
        || name.starts_with("ggml-vocab-")
        || name.contains("imatrix")
    {
        return true;
    }
    if name.contains("-mtp-") && !name.contains("merged") {
        return true;
    }
    if name.contains("-of-0") && !name.contains("-00001-of-") {
        return true;
    }
    if is_multishard_three_or_more(path) {
        return true;
    }
    false
}

fn is_multishard_three_or_more(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some(idx) = stem.rfind("-00001-of-") else {
        return false;
    };
    let rest = &stem[idx + "-00001-of-".len()..];
    rest.parse::<u32>().map(|n| n >= 3).unwrap_or(false)
}

/// Peek a GGUF header without loading weights to read `general.architecture` and size.
pub fn peek_gguf_model(path: &Path, source: &'static str) -> Option<DiscoveredModel> {
    if !path.is_file() || is_auxiliary_gguf(path) {
        return None;
    }
    // Skip files with an active aria2c control file so incomplete downloads are never opened.
    if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
        if path.with_file_name(format!("{fname}.aria2")).exists() {
            return None;
        }
    }
    let meta = fs::metadata(path).ok()?;
    let gguf = GgufFile::open(path).ok()?;
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("unknown")
        .to_ascii_lowercase();
    let display_name = clean_model_display_name(path);
    let quant_hint = infer_quant_hint(path);
    Some(DiscoveredModel {
        path: path.to_path_buf(),
        arch,
        file_bytes: meta.len(),
        display_name,
        quant_hint,
        source,
    })
}

fn quant_rank(q: &str) -> u8 {
    match q {
        "q4_k" => 0,
        "q5_k" => 1,
        "q6_k" => 2,
        "q8_k" => 3,
        "q8_0" => 3,
        "q5_1" => 4,
        "q5_0" => 5,
        "q4_0" => 6,
        _ => 7,
    }
}

fn cpu_size_tier(bytes: u64) -> u8 {
    // Prefer 1.5B-7B (~800 MiB .. 6 GiB) over 0.5B (< 800 MiB) or oversized (> 6 GiB)
    if (800 * MIB..=6 * GIB).contains(&bytes) {
        0
    } else if bytes < 800 * MIB {
        1
    } else {
        2
    }
}

/// Deterministically choose the best model from a candidate slice for CPU or GPU mode.
pub fn select_best_model(
    candidates: &[DiscoveredModel],
    prefer_gpu: bool,
) -> Option<DiscoveredModel> {
    if prefer_gpu {
        let mut gpu: Vec<&DiscoveredModel> = candidates
            .iter()
            .filter(|m| m.is_gpu_compatible())
            .collect();
        gpu.sort_by_key(|m| {
            let name_low = m.display_name.to_ascii_lowercase();
            // Tier 0: single-5090 native Qwen4 (<= 26 GiB, e.g. Qwen4-35B-A3B-UD-Q4_K_XL)
            // Tier 1: larger Qwen4 checkpoints (e.g. Qwen4-35B-A3B-UD-Q8_K_XL)
            // Tier 2: merged 125B checkpoints (e.g. Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged)
            // Tier 3: unmerged / legacy qwen4exp checkpoints
            let gen_tier: u8 =
                if name_low.starts_with("qwen4") && m.file_bytes <= SINGLE_5090_MODEL_CAP_BYTES {
                    0
                } else if name_low.starts_with("qwen4") {
                    1
                } else if name_low.contains("merged") {
                    2
                } else {
                    3
                };
            (
                gen_tier,
                quant_rank(&m.quant_hint),
                Reverse(m.file_bytes),
                m.display_name.clone(),
            )
        });
        gpu.first().copied().cloned()
    } else {
        let mut cpu: Vec<&DiscoveredModel> = candidates
            .iter()
            .filter(|m| m.is_cpu_compatible())
            .collect();
        cpu.sort_by_key(|m| {
            (
                quant_rank(&m.quant_hint),
                cpu_size_tier(m.file_bytes),
                m.display_name.clone(),
            )
        });
        cpu.first().copied().cloned()
    }
}

/// Standard portable model search directories in strict priority order:
/// 1. `${XDG_CACHE_HOME:-$HOME/.cache}/crucible/models`
/// 2. `${XDG_DATA_HOME:-$HOME/.local/share}/crucible/models`
/// 3. `$HOME/models` (including 1 level of subdirectories)
/// 4. `/tmp/crucible-v26-quants` (lowest-priority local dev fallback)
pub fn default_model_search_dirs() -> Vec<(PathBuf, &'static str, bool)> {
    let home = env::var("HOME").ok().filter(|s| !s.trim().is_empty());
    let xdg_cache = env::var("XDG_CACHE_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let xdg_data = env::var("XDG_DATA_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let mut dirs = Vec::new();
    if let Ok(custom) = crate::askel_env("MODELS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            dirs.push((PathBuf::from(trimmed), "models-env", true));
        }
    }
    if let Some(c) = xdg_cache {
        dirs.push((PathBuf::from(&c).join("askel/models"), "xdg-cache", true));
        dirs.push((PathBuf::from(c).join("crucible/models"), "xdg-cache", true));
    } else if let Some(ref h) = home {
        dirs.push((
            PathBuf::from(h).join(".cache/askel/models"),
            "xdg-cache",
            true,
        ));
        dirs.push((
            PathBuf::from(h).join(".cache/crucible/models"),
            "xdg-cache",
            true,
        ));
    }

    if let Some(d) = xdg_data {
        dirs.push((PathBuf::from(&d).join("askel/models"), "xdg-data", true));
        dirs.push((PathBuf::from(d).join("crucible/models"), "xdg-data", true));
    } else if let Some(ref h) = home {
        dirs.push((
            PathBuf::from(h).join(".local/share/askel/models"),
            "xdg-data",
            true,
        ));
        dirs.push((
            PathBuf::from(h).join(".local/share/crucible/models"),
            "xdg-data",
            true,
        ));
    }

    if let Some(ref h) = home {
        dirs.push((PathBuf::from(h).join("models"), "home-models", true));
    }

    dirs.push((PathBuf::from("/tmp/crucible-v26-quants"), "tmp-fallback", false));
    dirs
}

/// Default persistent session directory (`${XDG_STATE_HOME:-$HOME/.local/state}/askel/sessions`).
pub fn default_state_dir() -> PathBuf {
    if let Ok(state) = env::var("XDG_STATE_HOME") {
        if !state.trim().is_empty() {
            return PathBuf::from(state).join("askel/sessions");
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".local/state/askel/sessions");
        }
    }
    env::temp_dir().join("askel-sessions")
}

fn collect_gguf_paths_depth(dir: &Path, max_depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_file() {
            if p.extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            {
                out.push(p);
            }
        } else if max_depth > 0 && p.is_dir() {
            collect_gguf_paths_depth(&p, max_depth - 1, out);
        }
    }
}

fn collect_ggufs_in_dir(dir: &Path, source: &'static str, recurse: bool) -> Vec<DiscoveredModel> {
    let mut paths: Vec<PathBuf> = Vec::new();
    collect_gguf_paths_depth(dir, if recurse { 2 } else { 0 }, &mut paths);
    paths
        .into_iter()
        .filter_map(|p| peek_gguf_model(&p, source))
        .collect()
}

/// Calm 4-line onboarding hint when no compatible GGUF is found locally.
pub fn missing_model_hint(prefer_gpu: bool) -> String {
    if prefer_gpu {
        "No compatible GPU GGUF model (qwen4exp) found.\n\
         Drop a model into ~/.cache/askel/models/ or pass --model <path> (or ASKEL_MODEL).\n\
         For zero-GPU CPU mode, drop a Qwen2.5 or Qwen3 GGUF (Q4_K_M recommended) into ~/.cache/askel/models/.\n\
         Note: `askel test` and `askel doctor` work immediately with no model."
            .to_string()
    } else {
        "No compatible CPU GGUF model (qwen2/qwen3) found.\n\
         Drop a Qwen2.5 or Qwen3 GGUF (e.g. qwen2.5-1.5b-q4_k_m.gguf) into ~/.cache/askel/models/.\n\
         Or specify one directly via --model <path> or ASKEL_MODEL=<path>.\n\
         Note: `askel test` and `askel doctor` work immediately with no model."
            .to_string()
    }
}

fn resolve_model_spec(
    spec: &Path,
    source: &'static str,
    prefer_gpu: bool,
    dirs: &[(PathBuf, &'static str, bool)],
    not_found_label: &str,
    invalid_label: &str,
) -> Result<DiscoveredModel, String> {
    if spec.is_file() {
        return peek_gguf_model(spec, source)
            .ok_or_else(|| format!("{invalid_label} is not a readable standalone GGUF model"));
    }
    if spec.is_dir() {
        let mut found = collect_ggufs_in_dir(spec, source, true);
        found.retain(|m| {
            if prefer_gpu {
                m.is_gpu_compatible()
            } else {
                m.is_cpu_compatible()
            }
        });
        found.sort_by_key(|m| (quant_rank(&m.quant_hint), m.display_name.clone()));
        if let Some(m) = found.into_iter().next() {
            return Ok(m);
        }
    }
    if let Some(raw) = spec.to_str() {
        let query = raw.trim();
        if !query.is_empty() && !query.contains('/') && !query.contains('\\') {
            let q_low = query.to_ascii_lowercase();
            let q_stem = q_low.strip_suffix(".gguf").unwrap_or(&q_low);
            let mut pool: Vec<DiscoveredModel> = Vec::new();
            for (dir, _, recurse) in dirs {
                for mut m in collect_ggufs_in_dir(dir, source, *recurse) {
                    let ok = if prefer_gpu {
                        m.is_gpu_compatible()
                    } else {
                        m.is_cpu_compatible()
                    };
                    if ok && !pool.iter().any(|p| p.path == m.path) {
                        m.source = source;
                        pool.push(m);
                    }
                }
            }
            if let Some(exact) = pool
                .iter()
                .find(|m| m.display_name.eq_ignore_ascii_case(q_stem))
                .cloned()
            {
                return Ok(exact);
            }
            let tokens: Vec<&str> = q_stem
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
                .filter(|t| !t.is_empty())
                .collect();
            let mut matches: Vec<DiscoveredModel> = pool
                .into_iter()
                .filter(|m| {
                    let d = m.display_name.to_ascii_lowercase();
                    d.contains(q_stem)
                        || (!tokens.is_empty() && tokens.iter().all(|tok| d.contains(tok)))
                })
                .collect();
            matches.sort_by_key(|m| (quant_rank(&m.quant_hint), m.display_name.clone()));
            if let Some(best) = matches.into_iter().next() {
                return Ok(best);
            }
        }
    }
    Err(format!("{not_found_label}: {}", spec.display()))
}

/// Testable model discovery core: `explicit > env_model > dirs[0] > dirs[1] > ...`.
pub fn discover_model_in_dirs(
    prefer_gpu: bool,
    explicit: Option<&Path>,
    env_model: Option<&str>,
    dirs: &[(PathBuf, &'static str, bool)],
) -> Result<DiscoveredModel, String> {
    if let Some(p) = explicit {
        return resolve_model_spec(
            p,
            "explicit",
            prefer_gpu,
            dirs,
            "model not found",
            &p.display().to_string(),
        );
    }

    if let Some(env_p) = env_model.map(str::trim).filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(env_p);
        return resolve_model_spec(
            &pb,
            "CRUCIBLE_MODEL",
            prefer_gpu,
            dirs,
            "CRUCIBLE_MODEL not found",
            &format!("CRUCIBLE_MODEL ({})", pb.display()),
        );
    }

    for (dir, source, recurse_1) in dirs {
        let found = collect_ggufs_in_dir(dir, source, *recurse_1);
        if let Some(best) = select_best_model(&found, prefer_gpu) {
            return Ok(best);
        }
    }

    Err(missing_model_hint(prefer_gpu))
}

/// Discover the best local GGUF model using the standard priority order.
pub fn discover_model(
    prefer_gpu: bool,
    explicit: Option<&Path>,
) -> Result<DiscoveredModel, String> {
    let env_model = crate::askel_env("MODEL").ok();
    let dirs = default_model_search_dirs();
    discover_model_in_dirs(prefer_gpu, explicit, env_model.as_deref(), &dirs)
}

/// Discover all compatible GGUF models across `dirs` (for `crucible models` / `doctor`).
pub fn discover_all_models_in_dirs(
    env_model: Option<&str>,
    dirs: &[(PathBuf, &'static str, bool)],
) -> Vec<DiscoveredModel> {
    let mut out = Vec::new();
    let mut seen: Vec<PathBuf> = Vec::new();
    if let Some(env_p) = env_model.map(str::trim).filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(env_p);
        if let Some(m) = peek_gguf_model(&pb, "CRUCIBLE_MODEL") {
            seen.push(m.path.clone());
            out.push(m);
        }
    }
    for (dir, source, recurse) in dirs {
        for m in collect_ggufs_in_dir(dir, source, *recurse) {
            if (m.is_cpu_compatible() || m.is_gpu_compatible()) && !seen.contains(&m.path) {
                seen.push(m.path.clone());
                out.push(m);
            }
        }
    }
    out
}

/// Discover all compatible GGUF models across standard directories (for `crucible doctor`).
pub fn discover_all_models() -> Vec<DiscoveredModel> {
    let env_model = crate::askel_env("MODEL").ok();
    let dirs = default_model_search_dirs();
    discover_all_models_in_dirs(env_model.as_deref(), &dirs)
}

/// Cross-backend model resolver for `--model <#|alias|name|path>` and interactive `/model <query>`:
/// 1. Tries `prefer_gpu` pool first so ambiguous queries honor `--gpu` vs CPU default.
/// 2. Supports `#1` / `1` 1-based index from `crucible models` / `/models`.
/// 3. Expands curated [`crate::model_catalog::QWEN_CATALOG`] preset aliases (`0.5b`, `1.5b`, `8b`, `qwen4`, `qwen4-q8`, `125b`).
/// 4. Falls back cleanly across CPU <-> GPU pools so `crucible --model qwen4` (without `--gpu`)
///    and `crucible --gpu --model 1.5b` resolve without manual flag juggling.
pub fn resolve_any_model_spec_in_dirs(
    spec: &Path,
    source: &'static str,
    prefer_gpu: bool,
    env_model: Option<&str>,
    dirs: &[(PathBuf, &'static str, bool)],
) -> Result<DiscoveredModel, String> {
    if let Ok(m) = resolve_model_spec(
        spec,
        source,
        prefer_gpu,
        dirs,
        "model not found",
        &spec.display().to_string(),
    ) {
        return Ok(m);
    }

    let all = discover_all_models_in_dirs(env_model, dirs);
    if let Some(raw) = spec.to_str() {
        let q = raw.trim();
        // 1-based numeric index (`1` or `#1`) matching `crucible models` / `/models`
        let idx_str = q.strip_prefix('#').unwrap_or(q);
        if !idx_str.is_empty() && idx_str.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if idx >= 1 && idx <= all.len() {
                    let mut chosen = all[idx - 1].clone();
                    chosen.source = source;
                    return Ok(chosen);
                }
                return Err(format!(
                    "model index #{idx} out of range ({} local model(s) installed; run `askel models`)",
                    all.len()
                ));
            }
        }

        // Natural backend keywords (`cpu`, `gpu`, `fast`)
        let q_low = q.to_ascii_lowercase();
        if q_low == "cpu" || q_low == "fast" {
            if let Some(mut m) = select_best_model(&all, false) {
                m.source = source;
                return Ok(m);
            }
        } else if q_low == "gpu" {
            if let Some(mut m) = select_best_model(&all, true) {
                m.source = source;
                return Ok(m);
            }
        }

        // Curated Qwen preset alias expansion (`8b`, `1.5b`, `qwen4`, `qwen4-q8`, `125b`, etc.)
        if let Some(preset) = crate::model_catalog::find_preset(q) {
            if let Some(first_file) = preset.files.first() {
                let p_stem = Path::new(first_file)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                let clean = p_stem.split("-00001-of-").next().unwrap_or(p_stem);
                if let Some(mut exact) = all
                    .iter()
                    .find(|m| m.display_name.eq_ignore_ascii_case(clean))
                    .cloned()
                {
                    exact.source = source;
                    return Ok(exact);
                }
                // Or match by parameter tag (`0.5b`, `1.5b`, `35b`, `125b`) within matching arch family
                let p_low = preset.params.to_ascii_lowercase();
                let mut fam_matches: Vec<DiscoveredModel> = all
                    .iter()
                    .filter(|m| {
                        m.is_gpu_compatible() == preset.is_gpu_arch()
                            && m.display_name.to_ascii_lowercase().contains(&p_low)
                    })
                    .cloned()
                    .collect();
                fam_matches.sort_by_key(|m| (quant_rank(&m.quant_hint), m.display_name.clone()));
                if let Some(mut m) = fam_matches.into_iter().next() {
                    m.source = source;
                    return Ok(m);
                }
            }
        }
    }

    // Cross-backend fallback (`!prefer_gpu`)
    if let Ok(m) = resolve_model_spec(
        spec,
        source,
        !prefer_gpu,
        dirs,
        "model not found",
        &spec.display().to_string(),
    ) {
        return Ok(m);
    }

    if let Some(raw) = spec.to_str() {
        let q = raw.trim();
        if let Some(preset) = crate::model_catalog::find_preset(q) {
            return Err(format!(
                "model '{}' is not installed locally.\nDownload it with: askel pull {}\nOr inspect installed models with: askel models",
                q, preset.id
            ));
        }
    }
    Err(format!(
        "model not found: {} (run `askel models` to list local and downloadable Qwen models)",
        spec.display()
    ))
}

/// Resolve `--model <spec>` or `CRUCIBLE_MODEL` across both CPU and GPU backends.
pub fn discover_any_model(
    prefer_gpu: bool,
    explicit: Option<&Path>,
) -> Result<DiscoveredModel, String> {
    let env_model = crate::askel_env("MODEL").ok();
    let dirs = default_model_search_dirs();
    if let Some(p) = explicit {
        return resolve_any_model_spec_in_dirs(p, "explicit", prefer_gpu, env_model.as_deref(), &dirs);
    }
    if let Some(env_p) = env_model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_any_model_spec_in_dirs(
            Path::new(env_p),
            "CRUCIBLE_MODEL",
            prefer_gpu,
            env_model.as_deref(),
            &dirs,
        );
    }
    discover_model_in_dirs(prefer_gpu, None, None, &dirs)
}

/// Locate a repository or installed artifact (e.g. `artifacts/agent-orchestrator.wasm` or
/// `target/qwen4_cuda.fatbin`) via env override, CWD, `<prefix>/share/askel/<rel_path>`,
/// `${XDG_DATA_HOME:-$HOME/.local/share}/askel/<rel_path>`, or `current_exe()` ancestor search.
pub fn discover_artifact(env_var: &str, rel_path: &str) -> Option<PathBuf> {
    let env_val = if let Some(suf) = env_var.strip_prefix("ASKEL_") {
        crate::askel_env(suf)
    } else if let Some(suf) = env_var.strip_prefix("CRUCIBLE_") {
        crate::askel_env(suf)
    } else {
        env::var(env_var)
    };
    if let Ok(val) = env_val {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            let pb = PathBuf::from(trimmed);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let cand = cwd.join(rel_path);
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(prefix) = exe.parent().and_then(|b| b.parent()) {
            for ns in ["share/askel", "share/crucible"] {
                let cand = prefix.join(ns).join(rel_path);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
        let mut cur = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            let cand = dir.join(rel_path);
            if cand.is_file() {
                return Some(cand);
            }
            cur = dir.parent();
        }
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            for ns in ["askel", "crucible"] {
                let cand = PathBuf::from(t).join(ns).join(rel_path);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    } else if let Ok(home) = env::var("HOME") {
        let t = home.trim();
        if !t.is_empty() {
            for ns in [".local/share/askel", ".local/share/crucible"] {
                let cand = PathBuf::from(t).join(ns).join(rel_path);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Locate Crucible's compiled CUDA kernel module, preferring the multi-arch `sm_80..sm_120` + PTX
/// `qwen4_cuda.fatbin` (`target/` or `artifacts/`) and falling back to `target/qwen4_sm120.cubin`.
pub fn discover_cuda_module() -> Option<PathBuf> {
    discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_cuda.fatbin")
        .or_else(|| discover_artifact("CRUCIBLE_CUBIN", "artifacts/qwen4_cuda.fatbin"))
        .or_else(|| discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin"))
        .or_else(|| discover_artifact("CRUCIBLE_CUBIN", "artifacts/qwen4_sm120.cubin"))
}

/// Locate the Crucible repository root (`rust-toolchain.toml` + `Cargo.toml`) from CWD or `current_exe()`.
pub fn discover_repo_root() -> Option<PathBuf> {
    if let Ok(cwd) = env::current_dir() {
        if cwd.join("rust-toolchain.toml").is_file() && cwd.join("Cargo.toml").is_file() {
            return Some(cwd);
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            if dir.join("rust-toolchain.toml").is_file() && dir.join("Cargo.toml").is_file() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

/// Safely detect the current Git branch name for a workspace without inheriting ambient git env.
pub fn detect_git_branch(ws_dir: &Path) -> Option<String> {
    if !ws_dir.join(".git").exists() {
        return None;
    }
    let out = Command::new("git")
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-C",
        ])
        .arg(ws_dir)
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let br = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if br.is_empty() {
        None
    } else {
        Some(br)
    }
}

/// Derive a clean default workspace name from a directory path.
pub fn workspace_name_from_dir(ws_dir: &Path) -> String {
    let canonical = fs::canonicalize(ws_dir).unwrap_or_else(|_| ws_dir.to_path_buf());
    canonical
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("workspace")
        .to_string()
}

/// Build a bounded compact repository summary (`Cargo.toml`, top-level entries, `src/` filenames,
/// and small `src/lib.rs` snippet when `<= 1.5 KiB`) so initial prefill stays fast (`< 1 s`).
/// Concise plain-text system prompt for interactive `crucible` workspaces (does not advertise
/// `<tools>` XML; autonomous tool execution lives inside `/fix`).
pub const INTERACTIVE_CHAT_SYSTEM_PROMPT: &str =
    "<|im_start|>system\nYou are Crucible, a concise local engineering assistant. Answer directly in plain text using the workspace context provided. Do not emit <tool_call> XML.<|im_end|>\n";

/// Build a bounded repository and passive hardware setting summary for zero-config workspace open.
pub fn build_compact_repo_context(ws_dir: &Path) -> String {
    build_compact_repo_context_with_store(ws_dir, None)
}

/// Build a bounded workspace + passive hardware setting + CAS/tool inventory summary (`< 1 ms`,
/// `0` `/dev/*` opens, `0` subprocesses), supporting empty non-repo directories naturally (`V55`).
pub fn build_compact_repo_context_with_store(
    ws_dir: &Path,
    tool_store: Option<&crate::wasm_tool_store::WasmToolStore>,
) -> String {
    let name = workspace_name_from_dir(ws_dir);
    let mut out = format!("Workspace: {name}\n");
    if let Some(br) = detect_git_branch(ws_dir) {
        out.push_str(&format!("Branch: {br}\n"));
    }
    out.push_str(&crate::hw_setting::build_passive_setting_summary(tool_store));

    let mut has_visible_files = false;
    if let Ok(rd) = fs::read_dir(ws_dir) {
        let mut top: Vec<String> = rd
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| !n.starts_with('.') && !matches!(n.as_str(), "target" | "node_modules"))
            .collect();
        top.sort();
        top.truncate(32);
        if !top.is_empty() {
            has_visible_files = true;
            out.push_str("Files: ");
            out.push_str(&top.join(", "));
            out.push('\n');
        }
    }
    if !has_visible_files {
        out.push_str(
            "Files: (empty bare directory; no code repository needed - forge, test, and compose WASIp2 tools directly via forge_wasm_tool and crucible_tools::call)\n",
        );
    }

    let cargo_toml = ws_dir.join("Cargo.toml");
    if let Ok(text) = fs::read_to_string(&cargo_toml) {
        out.push_str("\n--- Cargo.toml ---\n");
        for line in text.lines().take(32) {
            out.push_str(line);
            out.push('\n');
        }
    }

    let src_dir = ws_dir.join("src");
    if let Ok(rd) = fs::read_dir(&src_dir) {
        let mut src_files: Vec<String> = rd
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        src_files.sort();
        src_files.truncate(32);
        if !src_files.is_empty() {
            out.push_str("\nsrc/: ");
            out.push_str(&src_files.join(", "));
            out.push('\n');
        }
        // Include tiny src/lib.rs or src/main.rs directly so single-file crates have exact context.
        for fname in ["lib.rs", "main.rs"] {
            let p = src_dir.join(fname);
            if let Ok(meta) = fs::metadata(&p) {
                if meta.len() > 0 && meta.len() <= 1536 {
                    if let Ok(code) = fs::read_to_string(&p) {
                        out.push_str(&format!("\n--- src/{fname} ---\n"));
                        out.push_str(&code);
                        if !code.ends_with('\n') {
                            out.push('\n');
                        }
                    }
                }
            }
        }
    }

    for doc in ["README.md", "VISION.md"] {
        let p = ws_dir.join(doc);
        if let Ok(text) = fs::read_to_string(&p) {
            out.push_str(&format!("\n--- {doc} ---\n"));
            for line in text.lines().take(24) {
                out.push_str(line);
                out.push('\n');
            }
        }
    }

    // Hard cap at 3,072 bytes so prefill stays crisp on CPU.
    if out.len() > 3072 {
        let mut end = 3072;
        while !out.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        out.truncate(end);
        out.push_str("\n...[truncated]\n");
    }
    out
}

use crate::wasm_io_pipe::{PipeEndpoint, PipeSubcommand};

/// Subcommand action for interactive `/tools`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolsSubcommand {
    List,
    Inspect(String),
    Verify(Option<String>),
    Pack {
        tools: Vec<String>,
        out_path: PathBuf,
    },
    Unpack {
        path: PathBuf,
        trust_author: bool,
        trust_pubkey: Option<String>,
    },
    InspectCartridge(PathBuf),
    Rollback(String),
    Import {
        name: String,
        path: PathBuf,
        description: String,
    },
}

/// Subcommand action for interactive `/ui`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiSubcommand {
    Index,
    Open { tool: String, path: Option<String> },
    Stop,
}

/// Parsed minimalist interactive input line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    Open { dir: PathBuf, untrusted: bool },
    Switch(String),
    Fork(String),
    Test,
    Diff,
    Rollback,
    Promote(Option<String>),
    List,
    Status,
    Hw,
    Models,
    Model(String),
    Tools(ToolsSubcommand),
    Pipe(PipeSubcommand),
    Ui(UiSubcommand),
    Gfx {
        tool: String,
        protocol: Option<String>,
        path: Option<String>,
    },
    Reset,
    Compact(Option<usize>),
    Drop(Option<String>),
    Fix(String),
    Quit,
    Ask(String),
    Unknown(String),
}

/// Parse an interactive line: plain text defaults to `Ask`, leading `/` dispatches slash commands.
pub fn parse_interactive_line(line: &str) -> Option<SlashCommand> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.starts_with('/') {
        return Some(SlashCommand::Ask(trimmed.to_string()));
    }
    let mut parts = trimmed.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let rest: Vec<&str> = parts.collect();
    match cmd {
        "/help" | "/?" => Some(SlashCommand::Help),
        "/quit" | "/exit" => Some(SlashCommand::Quit),
        "/test" => Some(SlashCommand::Test),
        "/diff" => Some(SlashCommand::Diff),
        "/rollback" => Some(SlashCommand::Rollback),
        "/list" => Some(SlashCommand::List),
        "/status" => Some(SlashCommand::Status),
        "/hw" => Some(SlashCommand::Hw),
        "/verify" => match rest.as_slice() {
            [] | ["--all"] | ["all"] => {
                Some(SlashCommand::Tools(ToolsSubcommand::Verify(None)))
            }
            [p] if p.ends_with(".ask") || p.ends_with(".crb") => Some(SlashCommand::Tools(
                ToolsSubcommand::InspectCartridge(PathBuf::from(p)),
            )),
            [name] => Some(SlashCommand::Tools(ToolsSubcommand::Verify(Some(
                (*name).to_string(),
            )))),
            _ => Some(SlashCommand::Unknown(
                "usage: /verify [tool_name | --all | file.ask]".into(),
            )),
        },
        "/pack" => match rest.as_slice() {
            [tool] => Some(SlashCommand::Tools(ToolsSubcommand::Pack {
                tools: vec![(*tool).to_string()],
                out_path: PathBuf::from(format!("{tool}.ask")),
            })),
            [tool, "-o", out] | [tool, "--out", out] | [tool, out] => {
                Some(SlashCommand::Tools(ToolsSubcommand::Pack {
                    tools: vec![(*tool).to_string()],
                    out_path: PathBuf::from(out),
                }))
            }
            _ => Some(SlashCommand::Unknown(
                "usage: /pack <tool> [out.ask]".into(),
            )),
        },
        "/unpack" => match rest.as_slice() {
            [path] => Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                path: PathBuf::from(path),
                trust_author: false,
                trust_pubkey: None,
            })),
            [path, "--trust-author"] => Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                path: PathBuf::from(path),
                trust_author: true,
                trust_pubkey: None,
            })),
            [path, "--trust-pubkey", pk] => Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                path: PathBuf::from(path),
                trust_author: false,
                trust_pubkey: Some((*pk).to_string()),
            })),
            _ => Some(SlashCommand::Unknown(
                "usage: /unpack <file.ask> [--trust-pubkey <64hex> | --trust-author]".into(),
            )),
        },
        "/models" => match rest.as_slice() {
            [] => Some(SlashCommand::Models),
            _ => Some(SlashCommand::Model(rest.join(" "))),
        },
        "/model" => match rest.as_slice() {
            [] => Some(SlashCommand::Models),
            _ => Some(SlashCommand::Model(rest.join(" "))),
        },
        "/tools" => match rest.as_slice() {
            [] => Some(SlashCommand::Tools(ToolsSubcommand::List)),
            ["verify"] | ["verify", "--all"] | ["verify", "all"] => {
                Some(SlashCommand::Tools(ToolsSubcommand::Verify(None)))
            }
            ["verify", name] => Some(SlashCommand::Tools(ToolsSubcommand::Verify(Some(
                (*name).to_string(),
            )))),
            ["pack", tool] => Some(SlashCommand::Tools(ToolsSubcommand::Pack {
                tools: vec![(*tool).to_string()],
                out_path: PathBuf::from(format!("{tool}.ask")),
            })),
            ["pack", tool, out] => Some(SlashCommand::Tools(ToolsSubcommand::Pack {
                tools: vec![(*tool).to_string()],
                out_path: PathBuf::from(out),
            })),
            ["unpack", path] => Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                path: PathBuf::from(path),
                trust_author: false,
                trust_pubkey: None,
            })),
            ["unpack", path, "--trust-author"] => {
                Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                    path: PathBuf::from(path),
                    trust_author: true,
                    trust_pubkey: None,
                }))
            }
            ["unpack", path, "--trust-pubkey", pk] => {
                Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                    path: PathBuf::from(path),
                    trust_author: false,
                    trust_pubkey: Some((*pk).to_string()),
                }))
            }
            ["inspect-ask", path]
            | ["inspect-crb", path]
            | ["inspect", path]
                if path.ends_with(".ask") || path.ends_with(".crb") =>
            {
                Some(SlashCommand::Tools(ToolsSubcommand::InspectCartridge(
                    PathBuf::from(path),
                )))
            }
            ["rollback", name] => Some(SlashCommand::Tools(ToolsSubcommand::Rollback(
                (*name).to_string(),
            ))),
            ["rollback"] => Some(SlashCommand::Unknown(
                "usage: /tools [name | verify [name] | pack <tool> [out.ask] | unpack <file.ask> | rollback <name> | import <name> <file.wasm> [desc]]".into(),
            )),
            ["import", name, path, tail @ ..] => {
                let desc = if tail.is_empty() {
                    format!("Imported WASIp2 component {name}")
                } else {
                    tail.join(" ")
                };
                Some(SlashCommand::Tools(ToolsSubcommand::Import {
                    name: (*name).to_string(),
                    path: PathBuf::from(path),
                    description: desc,
                }))
            }
            ["import", ..] => Some(SlashCommand::Unknown(
                "usage: /tools import <name> <file.wasm> [description]".into(),
            )),
            [p] if p.ends_with(".ask") || p.ends_with(".crb") => Some(SlashCommand::Tools(
                ToolsSubcommand::InspectCartridge(PathBuf::from(p)),
            )),
            [name] => Some(SlashCommand::Tools(ToolsSubcommand::Inspect((*name).to_string()))),
            _ => Some(SlashCommand::Unknown(
                "usage: /tools [name | verify [name] | pack <tool> [out.ask] | unpack <file.ask> | rollback <name> | import <name> <file.wasm> [desc]]".into(),
            )),
        },
        "/pipe" => match rest.as_slice() {
            [] | ["status"] => Some(SlashCommand::Pipe(PipeSubcommand::Status)),
            ["off"] | ["clear"] => Some(SlashCommand::Pipe(PipeSubcommand::ClearAll)),
            ["in", "off"] | ["in", "none"] => {
                Some(SlashCommand::Pipe(PipeSubcommand::SetIn(None)))
            }
            ["out", "off"] | ["out", "none"] => {
                Some(SlashCommand::Pipe(PipeSubcommand::SetOut(None)))
            }
            ["in", tool] => match PipeEndpoint::parse(tool, None) {
                Ok(ep) => Some(SlashCommand::Pipe(PipeSubcommand::SetIn(Some(ep)))),
                Err(e) => Some(SlashCommand::Unknown(e)),
            },
            ["in", tool, hw] => match PipeEndpoint::parse(tool, Some(hw)) {
                Ok(ep) => Some(SlashCommand::Pipe(PipeSubcommand::SetIn(Some(ep)))),
                Err(e) => Some(SlashCommand::Unknown(e)),
            },
            ["out", tool] => match PipeEndpoint::parse(tool, None) {
                Ok(ep) => Some(SlashCommand::Pipe(PipeSubcommand::SetOut(Some(ep)))),
                Err(e) => Some(SlashCommand::Unknown(e)),
            },
            ["out", tool, hw] => match PipeEndpoint::parse(tool, Some(hw)) {
                Ok(ep) => Some(SlashCommand::Pipe(PipeSubcommand::SetOut(Some(ep)))),
                Err(e) => Some(SlashCommand::Unknown(e)),
            },
            _ => Some(SlashCommand::Unknown(
                "usage: /pipe [in <tool> [hw:mic] | out <tool> [hw:pcm] | off]".into(),
            )),
        },
        "/listen" => Some(SlashCommand::Pipe(PipeSubcommand::Listen(rest.join(" ")))),
        "/ui" => match rest.as_slice() {
            [] => Some(SlashCommand::Ui(UiSubcommand::Index)),
            ["stop"] => Some(SlashCommand::Ui(UiSubcommand::Stop)),
            ["--tty", tool] => Some(SlashCommand::Gfx {
                tool: (*tool).to_string(),
                protocol: None,
                path: None,
            }),
            ["--tty", tool, path] => Some(SlashCommand::Gfx {
                tool: (*tool).to_string(),
                protocol: None,
                path: Some((*path).to_string()),
            }),
            [tool] => Some(SlashCommand::Ui(UiSubcommand::Open {
                tool: (*tool).to_string(),
                path: None,
            })),
            [tool, path] => Some(SlashCommand::Ui(UiSubcommand::Open {
                tool: (*tool).to_string(),
                path: Some((*path).to_string()),
            })),
            _ => Some(SlashCommand::Unknown(
                "usage: /ui [tool [workspace_path] | --tty <tool> [path] | stop]".into(),
            )),
        },
        "/gfx" => match rest.as_slice() {
            [tool] => Some(SlashCommand::Gfx {
                tool: (*tool).to_string(),
                protocol: None,
                path: None,
            }),
            [tool, second] => {
                let low = second.to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    "kitty" | "apc" | "iterm" | "iterm2" | "osc1337" | "1337" | "sixel" | "dcs"
                        | "blocks" | "halfblock" | "ansi" | "utf8"
                ) {
                    Some(SlashCommand::Gfx {
                        tool: (*tool).to_string(),
                        protocol: Some(low),
                        path: None,
                    })
                } else {
                    Some(SlashCommand::Gfx {
                        tool: (*tool).to_string(),
                        protocol: None,
                        path: Some((*second).to_string()),
                    })
                }
            }
            [tool, proto, path] => Some(SlashCommand::Gfx {
                tool: (*tool).to_string(),
                protocol: Some(proto.to_ascii_lowercase()),
                path: Some((*path).to_string()),
            }),
            _ => Some(SlashCommand::Unknown(
                "usage: /gfx <tool> [kitty|iterm2|sixel|blocks] [workspace_path]".into(),
            )),
        },
        "/reset" | "/clear" => Some(SlashCommand::Reset),
        "/compact" => match rest.as_slice() {
            [] => Some(SlashCommand::Compact(None)),
            [n_str] => match n_str.parse::<usize>() {
                Ok(n) => Some(SlashCommand::Compact(Some(n))),
                Err(_) => Some(SlashCommand::Unknown(
                    "usage: /compact [keep_tool_steps]".into(),
                )),
            },
            _ => Some(SlashCommand::Unknown(
                "usage: /compact [keep_tool_steps]".into(),
            )),
        },
        "/open" => {
            let mut dir: Option<PathBuf> = None;
            let mut untrusted = false;
            for tok in rest {
                if tok == "--untrusted" {
                    untrusted = true;
                } else if dir.is_none() {
                    dir = Some(PathBuf::from(tok));
                }
            }
            match dir {
                Some(d) => Some(SlashCommand::Open { dir: d, untrusted }),
                None => Some(SlashCommand::Unknown("usage: /open <dir> [--untrusted]".into())),
            }
        }
        "/switch" => match rest.first() {
            Some(name) => Some(SlashCommand::Switch((*name).to_string())),
            None => Some(SlashCommand::Unknown("usage: /switch <name>".into())),
        },
        "/fork" => match rest.first() {
            Some(label) => Some(SlashCommand::Fork((*label).to_string())),
            None => Some(SlashCommand::Unknown("usage: /fork <label>".into())),
        },
        "/promote" => {
            let msg = rest.join(" ");
            let msg = msg.trim().trim_matches('"').trim_matches('\'').to_string();
            Some(SlashCommand::Promote(if msg.is_empty() {
                None
            } else {
                Some(msg)
            }))
        }
        "/drop" => Some(SlashCommand::Drop(rest.first().map(|s| (*s).to_string()))),
        "/fix" => {
            let task = rest.join(" ");
            if task.trim().is_empty() {
                Some(SlashCommand::Unknown("usage: /fix <task>".into()))
            } else {
                Some(SlashCommand::Fix(task))
            }
        }
        other => Some(SlashCommand::Unknown(format!(
            "unknown command '{other}' (type /help)"
        ))),
    }
}

/// Format a human-readable size in MiB or GiB.
pub fn format_size(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    }
}

/// Resolved GPU pipeline topology (`Single`, `Dual`, or `Tri` RTX 5090).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuTopology {
    Single { cuda_visible: String },
    Dual { cuda_visible: String },
    Tri { cuda_visible: String },
}

impl GpuTopology {
    pub fn cuda_visible_devices(&self) -> &str {
        match self {
            GpuTopology::Single { cuda_visible }
            | GpuTopology::Dual { cuda_visible }
            | GpuTopology::Tri { cuda_visible } => cuda_visible,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            GpuTopology::Single { .. } => "single-GPU",
            GpuTopology::Dual { .. } => "dual-GPU",
            GpuTopology::Tri { .. } => "tri-GPU",
        }
    }

    /// Parse integer device ordinals (`"0"`, `"0,2"`, `"0,1,2"`), returning `None` if UUIDs are used.
    pub fn parsed_ordinals(&self) -> Option<Vec<i32>> {
        let mut out = Vec::new();
        for item in self.cuda_visible_devices().split(',') {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            out.push(trimmed.parse::<i32>().ok()?);
        }
        (!out.is_empty()).then_some(out)
    }
}

/// Count online NVIDIA device nodes (`/dev/nvidia0`..`/dev/nvidia2`) without loading `libcuda.so.1`.
pub fn count_nvidia_dev_nodes() -> usize {
    let mut n = 0usize;
    for idx in 0..3 {
        if Path::new(&format!("/dev/nvidia{idx}")).exists() {
            n += 1;
        } else {
            break;
        }
    }
    n
}

/// Pure topology resolver (`explicit --gpus` > `CUDA_VISIBLE_DEVICES` > `/dev/nvidia*` count).
pub fn resolve_gpu_topology(
    explicit_gpus: Option<&str>,
    env_cuda_visible: Option<&str>,
    dev_nvidia_count: usize,
) -> GpuTopology {
    let parse_list = |raw: &str| -> Option<GpuTopology> {
        let trimmed = raw.trim();
        let items: Vec<&str> = trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        match items.len() {
            0 => None,
            1 => Some(GpuTopology::Single {
                cuda_visible: items.join(","),
            }),
            2 => Some(GpuTopology::Dual {
                cuda_visible: items.join(","),
            }),
            _ => Some(GpuTopology::Tri {
                cuda_visible: items[..3].join(","),
            }),
        }
    };

    if let Some(s) = explicit_gpus.and_then(parse_list) {
        return s;
    }
    if let Some(s) = env_cuda_visible.and_then(parse_list) {
        return s;
    }
    match dev_nvidia_count {
        3.. => GpuTopology::Tri {
            cuda_visible: "0,1,2".into(),
        },
        2 => GpuTopology::Dual {
            cuda_visible: "0,1".into(),
        },
        _ => GpuTopology::Single {
            cuda_visible: "0".into(),
        },
    }
}

/// Primary GGUF size threshold below which a single Gen5 x16 RTX 5090 (`32 GiB`) holds
/// 100% of weights + experts with `>= 6 GiB` headroom for KV/SSM slabs and avoids inter-GPU hops.
pub const SINGLE_5090_MODEL_CAP_BYTES: u64 = 26 * 1024 * 1024 * 1024;

/// Model-size-aware topology resolver: explicit `--gpus` or `CUDA_VISIBLE_DEVICES` always win;
/// otherwise models fitting cleanly on GPU 0 (`<= 26 GiB`, e.g. `Qwen4-35B-A3B-UD-Q4_K_XL` at
/// `23.02 GiB`) default to single Gen5 x16 GPU `0` (`2.3x` faster cold load, faster decode,
/// and leaves GPUs `1..` at `0 MiB` VRAM), while larger models (`UD-Q8_K_XL`, `125B`) spread
/// across all available GPUs.
pub fn resolve_gpu_topology_for_model(
    explicit_gpus: Option<&str>,
    env_cuda_visible: Option<&str>,
    dev_nvidia_count: usize,
    primary_gguf_bytes: u64,
) -> GpuTopology {
    if explicit_gpus.map(|s| !s.trim().is_empty()).unwrap_or(false)
        || env_cuda_visible.map(|s| !s.trim().is_empty()).unwrap_or(false)
    {
        return resolve_gpu_topology(explicit_gpus, env_cuda_visible, dev_nvidia_count);
    }
    if primary_gguf_bytes > 0 && primary_gguf_bytes <= SINGLE_5090_MODEL_CAP_BYTES && dev_nvidia_count >= 1 {
        return GpuTopology::Single {
            cuda_visible: "0".into(),
        };
    }
    resolve_gpu_topology(explicit_gpus, env_cuda_visible, dev_nvidia_count)
}

/// Detect GPU pipeline topology and apply `CUDA_VISIBLE_DEVICES` BEFORE `dlopen("libcuda.so.1")`.
pub fn detect_and_pin_gpu_topology(explicit_gpus: Option<&str>) -> GpuTopology {
    detect_and_pin_gpu_topology_for_model(explicit_gpus, 0)
}

/// Model-size-aware variant of `detect_and_pin_gpu_topology`.
pub fn detect_and_pin_gpu_topology_for_model(
    explicit_gpus: Option<&str>,
    primary_gguf_bytes: u64,
) -> GpuTopology {
    let env_cvd = env::var("CUDA_VISIBLE_DEVICES").ok();
    let topo = resolve_gpu_topology_for_model(
        explicit_gpus,
        env_cvd.as_deref(),
        count_nvidia_dev_nodes(),
        primary_gguf_bytes,
    );
    if explicit_gpus.is_some() || env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        env::set_var("CUDA_VISIBLE_DEVICES", topo.cuda_visible_devices());
    }
    topo
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid GGUF v3 file on disk with `general.architecture = <arch>`
    /// so discovery tests exercise real `GgufFile::open` header peeking without external fixtures.
    fn write_tiny_gguf(path: &Path, arch: &str) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_kv = 1
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING = 8
        let val = arch.as_bytes();
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val);
        // Align data section to 32 bytes
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, &buf).unwrap();
    }

    fn mk_tmp(tag: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "crucible-v32-cliux-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn model_discovery_priority_and_missing_hint() {
        let root = mk_tmp("prio");
        let explicit = root.join("explicit/qwen2.5-1.5b-q4_k_m.gguf");
        let env_p = root.join("env/qwen2.5-1.5b-q4_k_m.gguf");
        let xdg_cache = root.join("xdg_cache");
        let xdg_data = root.join("xdg_data");
        write_tiny_gguf(&explicit, "qwen2");
        write_tiny_gguf(&env_p, "qwen2");
        write_tiny_gguf(&xdg_cache.join("qwen2.5-1.5b-q4_k_m.gguf"), "qwen2");
        write_tiny_gguf(&xdg_data.join("qwen2.5-1.5b-q4_k_m.gguf"), "qwen2");

        let dirs = vec![
            (xdg_cache.clone(), "xdg-cache", false),
            (xdg_data.clone(), "xdg-data", false),
        ];

        // 1. Explicit wins over CRUCIBLE_MODEL and XDG
        let m1 = discover_model_in_dirs(false, Some(&explicit), env_p.to_str(), &dirs).unwrap();
        assert_eq!(m1.source, "explicit");
        assert_eq!(m1.path, explicit);

        // 2. CRUCIBLE_MODEL wins over XDG cache & data
        let m2 = discover_model_in_dirs(false, None, env_p.to_str(), &dirs).unwrap();
        assert_eq!(m2.source, "CRUCIBLE_MODEL");
        assert_eq!(m2.path, env_p);

        // 3. XDG cache wins over XDG data
        let m3 = discover_model_in_dirs(false, None, None, &dirs).unwrap();
        assert_eq!(m3.source, "xdg-cache");

        // 4. Removing XDG cache falls through to XDG data
        fs::remove_dir_all(&xdg_cache).unwrap();
        let m4 = discover_model_in_dirs(false, None, None, &dirs).unwrap();
        assert_eq!(m4.source, "xdg-data");

        // 5. Missing model returns calm 4-line hint mentioning ~/.cache/crucible/models/ and doctor/test
        fs::remove_dir_all(&xdg_data).unwrap();
        let err = discover_model_in_dirs(false, None, None, &dirs).unwrap_err();
        assert_eq!(err.lines().count(), 4);
        assert!(err.contains("~/.cache/askel/models/"));
        assert!(err.contains("askel test"));
        assert!(err.contains("askel doctor"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn arch_and_quant_preference_cpu_and_gpu() {
        let mk = |name: &str, arch: &str, bytes: u64| DiscoveredModel {
            path: PathBuf::from(format!("/models/{name}.gguf")),
            arch: arch.to_string(),
            file_bytes: bytes,
            display_name: name.to_string(),
            quant_hint: infer_quant_hint(Path::new(&format!("{name}.gguf"))),
            source: "test",
        };

        let candidates = vec![
            mk("qwen2.5-0.5b-q4_k_m", "qwen2", 400 * MIB),
            mk("qwen2.5-1.5b-q8_0", "qwen2", 1800 * MIB),
            mk("qwen2.5-1.5b-q6_k", "qwen2", 1400 * MIB),
            mk("qwen2.5-1.5b-q4_k_m", "qwen2", 1100 * MIB),
            mk("Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged", "qwen4exp", 105 * GIB),
        ];

        // CPU mode prefers q4_k over q8_0/q6_k and 1.5b over 0.5b
        let best_cpu = select_best_model(&candidates, false).unwrap();
        assert_eq!(best_cpu.display_name, "qwen2.5-1.5b-q4_k_m");

        // GPU mode selects qwen4exp (and prefers single-GPU Qwen4 Q4_K over Q8_K and 125B)
        let best_gpu = select_best_model(&candidates, true).unwrap();
        assert_eq!(best_gpu.arch, "qwen4exp");
        assert!(best_gpu.display_name.contains("merged"));

        let mut with_qwen4 = candidates.clone();
        with_qwen4.push(mk("Qwen4-35B-A3B-UD-Q8_K_XL", "qwen4exp", 38 * GIB));
        with_qwen4.push(mk("Qwen4-35B-A3B-UD-Q4_K_XL", "qwen4exp", 23 * GIB));
        let best_qwen4 = select_best_model(&with_qwen4, true).unwrap();
        assert_eq!(best_qwen4.display_name, "Qwen4-35B-A3B-UD-Q4_K_XL");

        // Auxiliary files are rejected; primary shard-1 (`-00001-of-`) is accepted
        assert!(is_auxiliary_gguf(Path::new("mmproj-BF16.gguf")));
        assert!(is_auxiliary_gguf(Path::new("mtp-Qwen3.8-Q8_0.gguf")));
        assert!(is_auxiliary_gguf(Path::new("engram-bf16.gguf")));
        assert!(is_auxiliary_gguf(Path::new("model-00002-of-00002.gguf")));
        assert!(!is_auxiliary_gguf(Path::new("model-00001-of-00002.gguf")));
        assert!(!is_auxiliary_gguf(Path::new(
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf"
        )));
    }

    #[test]
    fn slash_command_parser_covers_all_modes_and_plain_ask() {
        assert_eq!(parse_interactive_line("   "), None);
        assert_eq!(
            parse_interactive_line("What does add do?"),
            Some(SlashCommand::Ask("What does add do?".into()))
        );
        assert_eq!(
            parse_interactive_line("/fork exp"),
            Some(SlashCommand::Fork("exp".into()))
        );
        assert_eq!(parse_interactive_line("/test"), Some(SlashCommand::Test));
        assert_eq!(parse_interactive_line("/diff"), Some(SlashCommand::Diff));
        assert_eq!(
            parse_interactive_line("/tools"),
            Some(SlashCommand::Tools(ToolsSubcommand::List))
        );
        assert_eq!(
            parse_interactive_line("/tools code_outline"),
            Some(SlashCommand::Tools(ToolsSubcommand::Inspect(
                "code_outline".into()
            )))
        );
        assert_eq!(
            parse_interactive_line("/tools rollback code_outline"),
            Some(SlashCommand::Tools(ToolsSubcommand::Rollback(
                "code_outline".into()
            )))
        );
        assert_eq!(parse_interactive_line("/hw"), Some(SlashCommand::Hw));
        assert_eq!(
            parse_interactive_line("/verify"),
            Some(SlashCommand::Tools(ToolsSubcommand::Verify(None)))
        );
        assert_eq!(
            parse_interactive_line("/pack rc_scope scope.ask"),
            Some(SlashCommand::Tools(ToolsSubcommand::Pack {
                tools: vec!["rc_scope".into()],
                out_path: PathBuf::from("scope.ask"),
            }))
        );
        assert_eq!(
            parse_interactive_line("/unpack scope.ask --trust-author"),
            Some(SlashCommand::Tools(ToolsSubcommand::Unpack {
                path: PathBuf::from("scope.ask"),
                trust_author: true,
                trust_pubkey: None,
            }))
        );
        assert_eq!(
            parse_interactive_line("/ui"),
            Some(SlashCommand::Ui(UiSubcommand::Index))
        );
        assert_eq!(
            parse_interactive_line("/ui stop"),
            Some(SlashCommand::Ui(UiSubcommand::Stop))
        );
        assert_eq!(
            parse_interactive_line("/ui wave_lab src/lib.rs"),
            Some(SlashCommand::Ui(UiSubcommand::Open {
                tool: "wave_lab".into(),
                path: Some("src/lib.rs".into()),
            }))
        );
        assert_eq!(
            parse_interactive_line("/gfx wave_lab kitty src/lib.rs"),
            Some(SlashCommand::Gfx {
                tool: "wave_lab".into(),
                protocol: Some("kitty".into()),
                path: Some("src/lib.rs".into()),
            })
        );
        assert_eq!(
            parse_interactive_line("/ui --tty wave_lab"),
            Some(SlashCommand::Gfx {
                tool: "wave_lab".into(),
                protocol: None,
                path: None,
            })
        );
        assert_eq!(parse_interactive_line("/clear"), Some(SlashCommand::Reset));
        assert_eq!(parse_interactive_line("/reset"), Some(SlashCommand::Reset));
        assert_eq!(
            parse_interactive_line("/compact"),
            Some(SlashCommand::Compact(None))
        );
        assert_eq!(
            parse_interactive_line("/compact 2"),
            Some(SlashCommand::Compact(Some(2)))
        );
        assert_eq!(
            parse_interactive_line("/compact nope"),
            Some(SlashCommand::Unknown(
                "usage: /compact [keep_tool_steps]".into()
            ))
        );
        assert_eq!(
            parse_interactive_line("/rollback"),
            Some(SlashCommand::Rollback)
        );
        assert_eq!(
            parse_interactive_line("/promote"),
            Some(SlashCommand::Promote(None))
        );
        assert_eq!(
            parse_interactive_line("/promote Fix add overflow"),
            Some(SlashCommand::Promote(Some("Fix add overflow".into())))
        );
        assert_eq!(
            parse_interactive_line("/open ./inbox --untrusted"),
            Some(SlashCommand::Open {
                dir: PathBuf::from("./inbox"),
                untrusted: true,
            })
        );
        assert_eq!(
            parse_interactive_line("/open ./app"),
            Some(SlashCommand::Open {
                dir: PathBuf::from("./app"),
                untrusted: false,
            })
        );
        assert_eq!(
            parse_interactive_line("/switch demo"),
            Some(SlashCommand::Switch("demo".into()))
        );
        assert_eq!(
            parse_interactive_line("/drop demo@exp"),
            Some(SlashCommand::Drop(Some("demo@exp".into())))
        );
        assert_eq!(
            parse_interactive_line("/fix repair failing unit test"),
            Some(SlashCommand::Fix("repair failing unit test".into()))
        );
        assert_eq!(parse_interactive_line("/quit"), Some(SlashCommand::Quit));
    }

    #[test]
    fn gpu_topology_auto_detects_tri_and_falls_back_to_dual_and_honors_override() {
        assert_eq!(
            resolve_gpu_topology(None, None, 3),
            GpuTopology::Tri {
                cuda_visible: "0,1,2".into()
            }
        );
        assert_eq!(
            resolve_gpu_topology(None, None, 2),
            GpuTopology::Dual {
                cuda_visible: "0,1".into()
            }
        );
        assert_eq!(
            resolve_gpu_topology(None, None, 1),
            GpuTopology::Single {
                cuda_visible: "0".into()
            }
        );
        assert_eq!(
            resolve_gpu_topology(Some("0,1"), Some("0,1,2"), 3),
            GpuTopology::Dual {
                cuda_visible: "0,1".into()
            }
        );
        assert_eq!(
            resolve_gpu_topology(None, Some("0,1"), 3),
            GpuTopology::Dual {
                cuda_visible: "0,1".into()
            }
        );
        assert_eq!(
            resolve_gpu_topology(Some("0,1,2"), None, 2),
            GpuTopology::Tri {
                cuda_visible: "0,1,2".into()
            }
        );
    }

    #[test]
    fn split_shard_depth2_discovery_cleans_name_and_skips_aria2_and_aux() {
        let root = mk_tmp("v41-split");
        let q4_s1 = root.join("Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        let q4_s2 = root.join("Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
        let q8_s1 = root.join("Qwen4-35B-A3B/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf");
        let engram = root.join("Qwen4-35B-A3B/engram/engram-bf16.gguf");
        write_tiny_gguf(&q4_s1, "qwen4exp");
        write_tiny_gguf(&q4_s2, "qwen4exp");
        write_tiny_gguf(&q8_s1, "qwen4");
        write_tiny_gguf(&engram, "qwen4exp");
        // Mark q8_s1 as actively downloading via .aria2 control file -> must be skipped!
        fs::write(
            q8_s1.with_file_name("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf.aria2"),
            b"aria2",
        )
        .unwrap();

        let found = collect_ggufs_in_dir(&root, "home-models", true);
        assert_eq!(found.len(), 1, "expected only completed shard-1: {found:?}");
        assert_eq!(found[0].display_name, "Qwen4-35B-A3B-UD-Q4_K_XL");
        assert_eq!(found[0].quant_hint, "q4_k");
        assert!(found[0].is_gpu_compatible());

        // Remove .aria2 -> q8_s1 is now discovered with q8_k hint and qwen4 arch!
        fs::remove_file(q8_s1.with_file_name("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf.aria2"))
            .unwrap();
        let found2 = collect_ggufs_in_dir(&root, "home-models", true);
        assert_eq!(found2.len(), 2, "expected both completed models: {found2:?}");
        let q8 = found2
            .iter()
            .find(|m| m.display_name == "Qwen4-35B-A3B-UD-Q8_K_XL")
            .unwrap();
        assert_eq!(q8.quant_hint, "q8_k");
        assert!(q8.is_gpu_compatible());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn model_size_aware_topology_prefers_single_for_q4_and_tri_for_q8_and_125b() {
        let q4_bytes = 23 * 1024 * 1024 * 1024u64;
        let q8_bytes = 38 * 1024 * 1024 * 1024u64;
        assert_eq!(
            resolve_gpu_topology_for_model(None, None, 3, q4_bytes),
            GpuTopology::Single { cuda_visible: "0".into() }
        );
        assert_eq!(
            resolve_gpu_topology_for_model(None, None, 3, q8_bytes),
            GpuTopology::Tri { cuda_visible: "0,1,2".into() }
        );
        // Explicit --gpus or CUDA_VISIBLE_DEVICES always overrides auto-sizing
        assert_eq!(
            resolve_gpu_topology_for_model(Some("0,2"), None, 3, q8_bytes),
            GpuTopology::Dual { cuda_visible: "0,2".into() }
        );
        assert_eq!(
            resolve_gpu_topology_for_model(None, Some("0,1,2"), 3, q4_bytes),
            GpuTopology::Tri { cuda_visible: "0,1,2".into() }
        );
    }

    #[test]
    fn named_and_directory_model_selector_resolves_qwen4_variants() {
        let root = mk_tmp("v41-named");
        let q4_dir = root.join("Qwen4-35B-A3B/UD-Q4_K_XL");
        let q8_dir = root.join("Qwen4-35B-A3B/UD-Q8_K_XL");
        let q4_s1 = q4_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        let q8_s1 = q8_dir.join("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf");
        let flash = root.join("Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf");
        write_tiny_gguf(&q4_s1, "qwen4exp");
        write_tiny_gguf(&q8_s1, "qwen4exp");
        write_tiny_gguf(&flash, "qwen4exp");
        let dirs = vec![(root.clone(), "home-models", true)];

        // Short token query `qwen4` prefers Q4_K over Q8_K
        let m_q4 = discover_model_in_dirs(true, Some(Path::new("qwen4")), None, &dirs).unwrap();
        assert_eq!(m_q4.path, q4_s1);
        assert_eq!(m_q4.source, "explicit");

        // Token query `qwen4-q8` and exact display name select Q8_K_XL
        let m_q8 = discover_model_in_dirs(true, Some(Path::new("qwen4-q8")), None, &dirs).unwrap();
        assert_eq!(m_q8.path, q8_s1);
        let m_q8_exact = discover_model_in_dirs(
            true,
            None,
            Some("Qwen4-35B-A3B-UD-Q8_K_XL"),
            &dirs,
        )
        .unwrap();
        assert_eq!(m_q8_exact.path, q8_s1);
        assert_eq!(m_q8_exact.source, "CRUCIBLE_MODEL");

        // Passing a directory resolves its primary shard-1 GGUF
        let m_dir = discover_model_in_dirs(true, Some(&q8_dir), None, &dirs).unwrap();
        assert_eq!(m_dir.path, q8_s1);

        // V45: Cross-backend `resolve_any_model_spec_in_dirs` resolves GPU `qwen4` even when
        // `prefer_gpu == false`, resolves `#1` numeric index, and suggests `crucible pull` on missing preset!
        let cpu_15b = root.join("qwen2.5-1.5b-q4_k_m.gguf");
        write_tiny_gguf(&cpu_15b, "qwen2");
        let auto_q4 =
            resolve_any_model_spec_in_dirs(Path::new("qwen4"), "explicit", false, None, &dirs)
                .unwrap();
        assert_eq!(auto_q4.path, q4_s1);
        let auto_15b =
            resolve_any_model_spec_in_dirs(Path::new("1.5b"), "explicit", true, None, &dirs)
                .unwrap();
        assert_eq!(auto_15b.path, cpu_15b);
        let idx_1 =
            resolve_any_model_spec_in_dirs(Path::new("#1"), "explicit", false, None, &dirs)
                .unwrap();
        assert!(!idx_1.display_name.is_empty());
        let pull_hint =
            resolve_any_model_spec_in_dirs(Path::new("qwen3-8b"), "explicit", false, None, &dirs)
                .unwrap_err();
        assert!(pull_hint.contains("askel pull qwen3-8b"), "{pull_hint}");

        assert_eq!(parse_interactive_line("/models"), Some(SlashCommand::Models));
        assert_eq!(parse_interactive_line("/model"), Some(SlashCommand::Models));
        assert_eq!(
            parse_interactive_line("/model qwen4-q8"),
            Some(SlashCommand::Model("qwen4-q8".into()))
        );

        let _ = fs::remove_dir_all(&root);
    }
}
