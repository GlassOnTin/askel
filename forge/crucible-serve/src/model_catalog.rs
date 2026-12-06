//! Hardware-aware Qwen model advisor, catalog, fit evaluator, topology sizer,
//! and resumable HuggingFace GGUF pull planner (`V45`).
//!
//! Pure Rust `std` with zero external crate bloat and zero hardcoded user paths.
//! Evaluates both installed local GGUFs and curated Qwen presets (`0.5B`..`125B`)
//! against live or synthetic [`HardwareProfile`] snapshots (`CPU`, `RAM`, cgroup
//! `MemoryMax`, per-GPU `VRAM`, and `sm_120` Blackwell cubin availability).

use std::cmp::Reverse;
use std::env;
use std::fs;
use std::path::Path;

use crucible_engine::nvml::NvmlProbe;
use crucible_engine::qwen4_loader::split_shard2_candidate;
use crucible_runtime::gguf::{GgufFile, GgufValue};

use crate::cli_ux::{format_size, resolve_gpu_topology, DiscoveredModel, GpuTopology};
use crate::hw_probe::{
    detect_x86_simd_flags, read_cgroup_memory_max_mib, read_proc_cpu_summary,
    read_proc_meminfo_mib, read_sysfs_bar1_vram_mib, read_sysfs_pcie_link_width,
};
pub use crate::hw_probe::{
    infer_nvidia_vram_mib_from_name, is_blackwell_sm120_gpu_name, is_cuda_sm80_plus_gpu_name,
};
pub use crate::model_pull::{build_pull_plan, default_pull_dir, execute_pull_plan, PullItem, PullPlan};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Per-GPU hardware capabilities probed without allocating VRAM (`0 MiB`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuCardInfo {
    pub index: u32,
    pub pci_bus_id: String,
    pub name: String,
    pub vram_total_mib: u64,
    pub vram_used_mib: u64,
    pub sm_120_capable: bool,
    pub pcie_link_width: Option<u8>,
}

impl GpuCardInfo {
    pub fn vram_free_mib(&self) -> u64 {
        self.vram_total_mib.saturating_sub(self.vram_used_mib)
    }
}

/// Host CPU, memory, cgroup, and GPU capability snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub cpu_model: String,
    pub logical_threads: usize,
    pub avx512_vnni: bool,
    pub avx2: bool,
    pub ram_total_mib: u64,
    pub ram_avail_mib: u64,
    pub cgroup_mem_max_mib: Option<u64>,
    pub gpus: Vec<GpuCardInfo>,
    pub cubin_available: bool,
}

impl HardwareProfile {
    /// Probe the current Linux host in `< 10 ms` at `0 MiB` VRAM without loading `libcuda.so.1`.
    pub fn detect(cubin_available: bool) -> Self {
        let (cpu_model, cpu_threads_proc) = read_proc_cpu_summary();
        let logical_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(cpu_threads_proc.max(1));
        let (avx512_vnni, avx2) = detect_x86_simd_flags();
        let (ram_total_mib, ram_avail_mib) = read_proc_meminfo_mib();
        let cgroup_mem_max_mib = read_cgroup_memory_max_mib();

        let cvd = env::var("CUDA_VISIBLE_DEVICES").ok();
        let cuda_hidden = cvd
            .as_deref()
            .map(|s| {
                let t = s.trim();
                t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none")
            })
            .unwrap_or(false);

        let mut gpus = Vec::new();
        if !cuda_hidden {
            let raw = NvmlProbe::doctor_snapshot();
            for (ordinal, g) in raw.into_iter().enumerate() {
                let total_mib = if g.total_mib > 0 {
                    g.total_mib
                } else {
                    read_sysfs_bar1_vram_mib(&g.pci_bus_id)
                        .or_else(|| infer_nvidia_vram_mib_from_name(&g.name))
                        .unwrap_or(0)
                };
                let pcie_link_width = read_sysfs_pcie_link_width(&g.pci_bus_id);
                let sm_120_capable = g
                    .compute_cap
                    .map(|(maj, _)| maj >= 8)
                    .unwrap_or_else(|| is_cuda_sm80_plus_gpu_name(&g.name));
                gpus.push(GpuCardInfo {
                    index: ordinal as u32,
                    pci_bus_id: g.pci_bus_id,
                    name: g.name,
                    vram_total_mib: total_mib,
                    vram_used_mib: g.used_mib,
                    sm_120_capable,
                    pcie_link_width,
                });
            }
            // If CUDA_VISIBLE_DEVICES selects a subset of ordinals (e.g. "0,2"), filter to match.
            if let Some(ref raw_cvd) = cvd {
                let parts: Vec<usize> = raw_cvd
                    .split(',')
                    .filter_map(|p| p.trim().parse::<usize>().ok())
                    .collect();
                if !parts.is_empty() {
                    let mut filtered = Vec::new();
                    for (new_idx, orig) in parts.into_iter().enumerate() {
                        if let Some(card) = gpus.get(orig).cloned() {
                            let mut remapped = card;
                            remapped.index = new_idx as u32;
                            filtered.push(remapped);
                        }
                    }
                    gpus = filtered;
                }
            }
        }

        Self {
            cpu_model,
            logical_threads,
            avx512_vnni,
            avx2,
            ram_total_mib,
            ram_avail_mib,
            cgroup_mem_max_mib,
            gpus,
            cubin_available,
        }
    }

    /// Effective available host RAM in MiB after honoring cgroup `MemoryMax` if active.
    pub fn effective_ram_avail_mib(&self) -> u64 {
        match self.cgroup_mem_max_mib {
            Some(cg) if cg > 0 => self.ram_avail_mib.min(cg),
            _ => self.ram_avail_mib,
        }
    }

    pub fn effective_ram_avail_bytes(&self) -> u64 {
        self.effective_ram_avail_mib() * MIB
    }

    /// Subset of detected GPUs supporting `sm_120` Blackwell kernels (`qwen4_sm120.cubin`).
    pub fn sm120_gpus(&self) -> Vec<&GpuCardInfo> {
        self.gpus.iter().filter(|g| g.sm_120_capable).collect()
    }

    /// True when at least one `sm_120` GPU and `qwen4_sm120.cubin` are ready.
    pub fn can_run_gpu_engine(&self) -> bool {
        self.cubin_available && !self.sm120_gpus().is_empty()
    }

    /// Format a compact 2-3 line hardware header for `crucible models`.
    pub fn format_summary_lines(&self) -> Vec<String> {
        let simd = if self.avx512_vnni {
            "AVX-512 VNNI"
        } else if self.avx2 {
            "AVX2"
        } else if cfg!(target_arch = "aarch64") {
            "NEON"
        } else {
            "scalar"
        };
        let cg_note = match self.cgroup_mem_max_mib {
            Some(cg) if cg < self.ram_total_mib => {
                format!(" (cgroup cap {:.1} GiB)", cg as f64 / 1024.0)
            }
            _ => String::new(),
        };
        let mut lines = vec![format!(
            "  cpu / ram:    {} ({} threads, {simd}) · {:.1} GiB avail / {:.1} GiB total{cg_note}",
            self.cpu_model,
            self.logical_threads,
            self.ram_avail_mib as f64 / 1024.0,
            self.ram_total_mib as f64 / 1024.0,
        )];
        if self.gpus.is_empty() {
            lines.push("  gpu engine:   none visible (CPU engine ready for Qwen2.5, Qwen3 & Qwen4 at 0 MiB VRAM)".into());
        } else {
            let total_vram_gib: f64 =
                self.gpus.iter().map(|g| g.vram_total_mib).sum::<u64>() as f64 / 1024.0;
            let sm_tag = if self.can_run_gpu_engine() {
                "sm_80+ CUDA module ready"
            } else if self.sm120_gpus().is_empty() {
                "pre-sm_80 GPU (runs CPU Qwen2.5/Qwen3/Qwen4; GPU kernels require NVIDIA sm_80+)"
            } else {
                "sm_80+ GPU present (missing target/qwen4_cuda.fatbin or qwen4_sm120.cubin)"
            };
            lines.push(format!(
                "  gpu engine:   {}x GPU ({total_vram_gib:.1} GiB VRAM combined · {sm_tag})",
                self.gpus.len()
            ));
            for g in &self.gpus {
                let link = g
                    .pcie_link_width
                    .map(|w| format!(" · PCIe x{w}"))
                    .unwrap_or_default();
                lines.push(format!(
                    "    [{}] {} ({}) · {:.1} GiB VRAM{link}",
                    g.index,
                    g.name,
                    g.pci_bus_id,
                    g.vram_total_mib as f64 / 1024.0,
                ));
            }
        }
        lines
    }
}

/// Hardware suitability classification for a local GGUF or catalog preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FitTier {
    /// Recommended balance of capability and decode speed on this machine.
    Optimal,
    /// Fits cleanly in available VRAM / RAM with comfortable KV headroom.
    Fits,
    /// Runs via DDR5 MoE hot-cache spill or uses >60% of available host RAM.
    TightOffload,
    /// Requires `sm_120` GPU / cubin not present on this host.
    UnsupportedGpuArch,
    /// Exceeds available VRAM or host RAM.
    TooLarge,
}

impl FitTier {
    pub fn label(self) -> &'static str {
        match self {
            FitTier::Optimal => "optimal",
            FitTier::Fits => "fits",
            FitTier::TightOffload => "tight-spill",
            FitTier::UnsupportedGpuArch => "needs-sm120",
            FitTier::TooLarge => "too-large",
        }
    }

    pub fn is_runnable(self) -> bool {
        matches!(self, FitTier::Optimal | FitTier::Fits | FitTier::TightOffload)
    }
}

/// Computed runtime fit and topology plan for a model on a [`HardwareProfile`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFit {
    pub tier: FitTier,
    pub backend: &'static str,
    pub recommended_topology: Option<GpuTopology>,
    pub est_vram_gib: f64,
    pub est_ram_gib: f64,
    pub note: String,
}

/// Inspected local GGUF model with companion shard bytes and hardware fit.
#[derive(Debug, Clone)]
pub struct InstalledModelReport {
    pub index: usize,
    pub model: DiscoveredModel,
    pub ple_bytes: u64,
    pub param_label: String,
    pub n_layers: Option<u32>,
    pub n_experts: Option<u32>,
    pub fit: ModelFit,
}

/// Curated open-weight Qwen GGUF preset in Crucible's built-in catalog.
#[derive(Debug, Clone, Copy)]
pub struct QwenPreset {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub family: &'static str,
    pub params: &'static str,
    pub quant: &'static str,
    pub arch: &'static str,
    pub primary_bytes: u64,
    pub ple_bytes: u64,
    pub hf_repo: &'static str,
    pub files: &'static [&'static str],
    pub subdir: Option<&'static str>,
    pub summary: &'static str,
}

impl QwenPreset {
    pub fn is_gpu_arch(&self) -> bool {
        matches!(self.arch, "qwen4" | "qwen4exp" | "qwen35" | "qwen3_5")
    }

    pub fn total_download_bytes(&self) -> u64 {
        self.primary_bytes + self.ple_bytes
    }
}

/// Built-in Qwen GGUF catalog spanning 0.5B ultraportables to 3x-GPU MoE workstations.
pub const QWEN_CATALOG: &[QwenPreset] = &[
    QwenPreset {
        id: "qwen3-0.6b",
        aliases: &["0.6b", "qwen3-0.6b-q8", "tiny"],
        family: "Qwen3",
        params: "0.6B",
        quant: "Q8_0",
        arch: "qwen3",
        primary_bytes: 670 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen3-0.6B-GGUF",
        files: &["Qwen3-0.6B-Q8_0.gguf"],
        subdir: None,
        summary: "Ultralight CPU Qwen3 (< 4 GiB RAM laptops, VMs, instant cold start)",
    },
    QwenPreset {
        id: "qwen2.5-0.5b",
        aliases: &["0.5b", "qwen2.5-0.5b-q8"],
        family: "Qwen2.5",
        params: "0.5B",
        quant: "Q8_0",
        arch: "qwen2",
        primary_bytes: 645 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        files: &["qwen2.5-0.5b-instruct-q8_0.gguf"],
        subdir: None,
        summary: "Compact CPU Qwen2.5-Instruct (~95 tok/s AVX-512, 0 MiB VRAM)",
    },
    QwenPreset {
        id: "qwen3-1.7b",
        aliases: &["1.7b", "qwen3-1.7b-q4"],
        family: "Qwen3",
        params: "1.7B",
        quant: "Q4_K_M",
        arch: "qwen3",
        primary_bytes: 1_140 * MIB,
        ple_bytes: 0,
        hf_repo: "unsloth/Qwen3-1.7B-GGUF",
        files: &["Qwen3-1.7B-Q4_K_M.gguf"],
        subdir: None,
        summary: "Fast CPU Qwen3 for 4-8 GiB RAM laptops with Q/K norm",
    },
    QwenPreset {
        id: "qwen2.5-1.5b-coder",
        aliases: &["1.5b", "1.5b-coder", "qwen2.5-1.5b"],
        family: "Qwen2.5-Coder",
        params: "1.5B",
        quant: "Q4_K_M",
        arch: "qwen2",
        primary_bytes: 1_080 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        files: &["qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"],
        subdir: None,
        summary: "Snappy CPU code assistant (~48 tok/s AVX-512, 4-8 GiB RAM)",
    },
    QwenPreset {
        id: "qwen2.5-3b-coder",
        aliases: &["3b", "3b-coder", "qwen2.5-3b"],
        family: "Qwen2.5-Coder",
        params: "3B",
        quant: "Q4_K_M",
        arch: "qwen2",
        primary_bytes: 2_010 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        files: &["qwen2.5-coder-3b-instruct-q4_k_m.gguf"],
        subdir: None,
        summary: "Balanced CPU coding model for 8-16 GiB RAM laptops",
    },
    QwenPreset {
        id: "qwen3-4b",
        aliases: &["4b", "qwen3-4b-q4"],
        family: "Qwen3",
        params: "4B",
        quant: "Q4_K_M",
        arch: "qwen3",
        primary_bytes: 2_560 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen3-4B-GGUF",
        files: &["Qwen3-4B-Q4_K_M.gguf"],
        subdir: None,
        summary: "General + tool-calling CPU Qwen3 for 8-16 GiB RAM machines",
    },
    QwenPreset {
        id: "qwen2.5-7b-coder",
        aliases: &["7b", "7b-coder", "qwen2.5-7b"],
        family: "Qwen2.5-Coder",
        params: "7B",
        quant: "Q4_K_M",
        arch: "qwen2",
        primary_bytes: 4_790 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        files: &["qwen2.5-coder-7b-instruct-q4_k_m.gguf"],
        subdir: None,
        summary: "Strong CPU Rust/Python coding model for 16-32 GiB RAM hosts",
    },
    QwenPreset {
        id: "qwen3-8b",
        aliases: &["8b", "qwen3-8b-q4"],
        family: "Qwen3",
        params: "8B",
        quant: "Q4_K_M",
        arch: "qwen3",
        primary_bytes: 5_150 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen3-8B-GGUF",
        files: &["Qwen3-8B-Q4_K_M.gguf"],
        subdir: None,
        summary: "Sweet-spot CPU Qwen3 for 16+ GiB RAM desktops (0 MiB VRAM)",
    },
    QwenPreset {
        id: "qwen2.5-14b-coder",
        aliases: &["14b-coder", "qwen2.5-14b"],
        family: "Qwen2.5-Coder",
        params: "14B",
        quant: "Q4_K_M",
        arch: "qwen2",
        primary_bytes: 9_210 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        files: &["qwen2.5-coder-14b-instruct-q4_k_m.gguf"],
        subdir: None,
        summary: "High-accuracy CPU coding model for 32+ GiB RAM workstations",
    },
    QwenPreset {
        id: "qwen3-14b",
        aliases: &["14b", "qwen3-14b-q4"],
        family: "Qwen3",
        params: "14B",
        quant: "Q4_K_M",
        arch: "qwen3",
        primary_bytes: 9_220 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen3-14B-GGUF",
        files: &["Qwen3-14B-Q4_K_M.gguf"],
        subdir: None,
        summary: "High-capacity CPU Qwen3 for 32+ GiB RAM workstations",
    },
    QwenPreset {
        id: "qwen3-32b",
        aliases: &["32b", "qwen3-32b-q4"],
        family: "Qwen3",
        params: "32B",
        quant: "Q4_K_M",
        arch: "qwen3",
        primary_bytes: 20_275 * MIB,
        ple_bytes: 0,
        hf_repo: "Qwen/Qwen3-32B-GGUF",
        files: &["Qwen3-32B-Q4_K_M.gguf"],
        subdir: None,
        summary: "Max-quality dense CPU Qwen3 for 64+ GiB DDR5 hosts",
    },
    QwenPreset {
        id: "qwen4-35b-a3b-q4",
        aliases: &["qwen4", "qwen4-q4", "35b", "35b-q4", "qwen4-35b"],
        family: "Qwen4-MoE",
        params: "35B-A3B",
        quant: "UD-Q4_K_XL",
        arch: "qwen4exp",
        primary_bytes: 23_572 * MIB,
        ple_bytes: 11_151 * MIB,
        hf_repo: "unsloth/Qwen4-35B-A3B-GGUF",
        files: &[
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        ],
        subdir: Some("Qwen4-35B-A3B"),
        summary: "Primary GPU agent model (1x 32 GiB or 2x 16 GiB sm_120 + DDR5 PLE, ~169 tok/s)",
    },
    QwenPreset {
        id: "qwen4-35b-a3b-q8",
        aliases: &["qwen4-q8", "35b-q8", "qwen4-35b-q8"],
        family: "Qwen4-MoE",
        params: "35B-A3B",
        quant: "UD-Q8_K_XL",
        arch: "qwen4exp",
        primary_bytes: 38_656 * MIB,
        ple_bytes: 20_685 * MIB,
        hf_repo: "unsloth/Qwen4-35B-A3B-GGUF",
        files: &[
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
        ],
        subdir: Some("Qwen4-35B-A3B"),
        summary: "Near-lossless Q8 Qwen4-MoE (2x/3x 32 GiB or 1x 96 GiB sm_120 + DDR5 PLE, ~137 tok/s)",
    },
    QwenPreset {
        id: "qwen3.8-125b-q4",
        aliases: &["qwen3.8", "125b", "qwen3.8-flash-next"],
        family: "Qwen3.8-MoE",
        params: "125B-A3B",
        quant: "UD-Q4_K_XL",
        arch: "qwen4exp",
        primary_bytes: 107_980 * MIB,
        ple_bytes: 0,
        hf_repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
        files: &["Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf"],
        subdir: Some("Qwen3.8-Flash-Next"),
        summary: "Frontier 125B 512-expert MoE (3x 32 GiB sm_120 + >= 64 GiB DDR5, ~96 tok/s)",
    },
];

/// Look up a curated [`QwenPreset`] by canonical ID or shorthand alias.
pub fn find_preset(query: &str) -> Option<&'static QwenPreset> {
    let q = query.trim().to_ascii_lowercase();
    let q = q.strip_suffix(".gguf").unwrap_or(&q);
    QWEN_CATALOG.iter().find(|p| {
        p.id.eq_ignore_ascii_case(q)
            || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(q))
    })
}

/// Evaluate how well a CPU (`qwen2`/`qwen3`) or GPU (`qwen4exp`) model fits `hw`.
pub fn evaluate_model_fit(
    primary_bytes: u64,
    ple_bytes: u64,
    is_gpu_arch: bool,
    param_hint: &str,
    hw: &HardwareProfile,
) -> ModelFit {
    let ram_avail = hw.effective_ram_avail_bytes();

    if is_gpu_arch {
        let est_ram_bytes = ple_bytes + 2_048 * MIB;
        let est_ram_gib = est_ram_bytes as f64 / GIB as f64;
        let est_vram_gib = (primary_bytes + 3_072 * MIB) as f64 / GIB as f64;

        let sm_gpus = hw.sm120_gpus();
        if sm_gpus.is_empty() || !hw.cubin_available {
            // Hybrid Qwen4 also runs at 0 MiB VRAM on the pure-Rust CPU engine when host RAM fits!
            let cpu_ram_bytes = primary_bytes + ple_bytes + 1_536 * MIB;
            let cpu_ram_gib = cpu_ram_bytes as f64 / GIB as f64;
            if cpu_ram_bytes <= ram_avail * 85 / 100 {
                let tier = if cpu_ram_bytes > ram_avail * 55 / 100 {
                    FitTier::TightOffload
                } else {
                    FitTier::Fits
                };
                return ModelFit {
                    tier,
                    backend: "cpu",
                    recommended_topology: None,
                    est_vram_gib: 0.0,
                    est_ram_gib: cpu_ram_gib,
                    note: format!("0 MiB VRAM · ~{cpu_ram_gib:.1} GiB RAM (CPU hybrid SSM+MoE)"),
                };
            }
            let note = if sm_gpus.is_empty() {
                "requires NVIDIA sm_80+ GPU or sufficient RAM for CPU hybrid mode".into()
            } else {
                "missing target/qwen4_cuda.fatbin (or target/qwen4_sm120.cubin)".into()
            };
            return ModelFit {
                tier: FitTier::UnsupportedGpuArch,
                backend: "gpu",
                recommended_topology: None,
                est_vram_gib,
                est_ram_gib,
                note,
            };
        }
        if est_ram_bytes > ram_avail {
            return ModelFit {
                tier: FitTier::TooLarge,
                backend: "gpu",
                recommended_topology: None,
                est_vram_gib,
                est_ram_gib,
                note: format!(
                    "needs ~{est_ram_gib:.1} GiB free RAM for PLE/host buffers (have {:.1} GiB)",
                    ram_avail as f64 / GIB as f64
                ),
            };
        }

        // Check 1-GPU fit first (fastest cold load, zero cross-GPU hops).
        let g0 = sm_gpus[0];
        let g0_cap_bytes = g0.vram_total_mib.saturating_sub(5_500) * MIB;
        if primary_bytes <= g0_cap_bytes {
            let topo = GpuTopology::Single {
                cuda_visible: g0.index.to_string(),
            };
            return ModelFit {
                tier: FitTier::Optimal,
                backend: "gpu",
                recommended_topology: Some(topo),
                est_vram_gib,
                est_ram_gib,
                note: if ple_bytes > 0 {
                    format!(
                        "1x GPU ({}) · ~{est_vram_gib:.1} GiB VRAM + {:.1} GiB RAM PLE",
                        g0.index,
                        ple_bytes as f64 / GIB as f64
                    )
                } else {
                    format!("1x GPU ({}) · ~{est_vram_gib:.1} GiB VRAM", g0.index)
                },
            };
        }

        // Check 2-GPU / 3-GPU 100% resident fit.
        if sm_gpus.len() >= 2 {
            let min2_mib = sm_gpus[0].vram_total_mib.min(sm_gpus[1].vram_total_mib);
            let dual_cap_bytes = min2_mib.saturating_sub(4_200) * 2 * MIB;
            if sm_gpus.len() >= 3 {
                let min3_mib = min2_mib.min(sm_gpus[2].vram_total_mib);
                let tri_cap_bytes = min3_mib.saturating_sub(4_200) * 3 * MIB;
                if primary_bytes <= tri_cap_bytes {
                    let topo = GpuTopology::Tri {
                        cuda_visible: format!(
                            "{},{},{}",
                            sm_gpus[0].index, sm_gpus[1].index, sm_gpus[2].index
                        ),
                    };
                    let per_gpu_gib =
                        (primary_bytes as f64 / 3.0 + 3.0 * GIB as f64) / GIB as f64;
                    return ModelFit {
                        tier: FitTier::Fits,
                        backend: "gpu",
                        recommended_topology: Some(topo),
                        est_vram_gib,
                        est_ram_gib,
                        note: format!(
                            "3x GPU ({},{},{}) · ~{per_gpu_gib:.1} GiB/GPU",
                            sm_gpus[0].index, sm_gpus[1].index, sm_gpus[2].index
                        ),
                    };
                }
                // Check 3-GPU + DDR5 hot-cache MoE spill (e.g. 125B 105 GiB on 3x 32 GiB + DDR5).
                let total_3gpu_bytes = (sm_gpus[0].vram_total_mib
                    + sm_gpus[1].vram_total_mib
                    + sm_gpus[2].vram_total_mib)
                    * MIB;
                let spill_bytes = primary_bytes.saturating_sub(total_3gpu_bytes * 75 / 100);
                if min3_mib >= 24_000 && primary_bytes <= 120 * GIB && ram_avail >= spill_bytes + 16 * GIB {
                    let topo = GpuTopology::Tri {
                        cuda_visible: format!(
                            "{},{},{}",
                            sm_gpus[0].index, sm_gpus[1].index, sm_gpus[2].index
                        ),
                    };
                    let spill_gib = (spill_bytes + 8 * GIB) as f64 / GIB as f64;
                    return ModelFit {
                        tier: FitTier::TightOffload,
                        backend: "gpu",
                        recommended_topology: Some(topo),
                        est_vram_gib: total_3gpu_bytes as f64 * 0.85 / GIB as f64,
                        est_ram_gib: spill_gib,
                        note: format!(
                            "3x GPU ({},{},{}) + ~{spill_gib:.0} GiB DDR5 MoE spill",
                            sm_gpus[0].index, sm_gpus[1].index, sm_gpus[2].index
                        ),
                    };
                }
            }
            if primary_bytes <= dual_cap_bytes {
                let topo = GpuTopology::Dual {
                    cuda_visible: format!("{},{}", sm_gpus[0].index, sm_gpus[1].index),
                };
                let per_gpu_gib = (primary_bytes as f64 / 2.0 + 3.0 * GIB as f64) / GIB as f64;
                let tier = if g0_cap_bytes < 20 * GIB {
                    FitTier::Optimal
                } else {
                    FitTier::Fits
                };
                return ModelFit {
                    tier,
                    backend: "gpu",
                    recommended_topology: Some(topo),
                    est_vram_gib,
                    est_ram_gib,
                    note: format!(
                        "2x GPU ({},{}) · ~{per_gpu_gib:.1} GiB/GPU",
                        sm_gpus[0].index, sm_gpus[1].index
                    ),
                };
            }
        }

        let have_vram_gib = sm_gpus.iter().map(|g| g.vram_total_mib).sum::<u64>() as f64 / 1024.0;
        return ModelFit {
            tier: FitTier::TooLarge,
            backend: "gpu",
            recommended_topology: None,
            est_vram_gib,
            est_ram_gib,
            note: format!(
                "needs ~{est_vram_gib:.1} GiB sm_120 VRAM (have {have_vram_gib:.1} GiB across {}x GPU)",
                sm_gpus.len()
            ),
        };
    }

    // CPU dense Qwen2 / Qwen3 sizing (`0 MiB` VRAM).
    let est_ram_bytes = primary_bytes + 640 * MIB;
    let est_ram_gib = est_ram_bytes as f64 / GIB as f64;
    let avail_gib = ram_avail as f64 / GIB as f64;

    if est_ram_bytes > ram_avail * 85 / 100 {
        return ModelFit {
            tier: FitTier::TooLarge,
            backend: "cpu",
            recommended_topology: None,
            est_vram_gib: 0.0,
            est_ram_gib,
            note: format!("needs ~{est_ram_gib:.1} GiB free RAM (have {avail_gib:.1} GiB)"),
        };
    }
    if est_ram_bytes > ram_avail * 60 / 100 {
        return ModelFit {
            tier: FitTier::TightOffload,
            backend: "cpu",
            recommended_topology: None,
            est_vram_gib: 0.0,
            est_ram_gib,
            note: format!("0 MiB VRAM · ~{est_ram_gib:.1} GiB RAM (tight in {avail_gib:.1} GiB avail)"),
        };
    }

    // Sweet-spot CPU tier depends on available host RAM & thread bandwidth.
    let sweet_spot = is_cpu_sweet_spot(primary_bytes, param_hint, ram_avail, hw.logical_threads);
    let tier = if sweet_spot && !hw.can_run_gpu_engine() {
        FitTier::Optimal
    } else {
        FitTier::Fits
    };
    let speed_note = if primary_bytes > 12 * GIB {
        "high quality, slower CPU GEMV"
    } else if sweet_spot {
        "CPU sweet spot"
    } else {
        "fits RAM cleanly"
    };
    ModelFit {
        tier,
        backend: "cpu",
        recommended_topology: None,
        est_vram_gib: 0.0,
        est_ram_gib,
        note: format!("0 MiB VRAM · ~{est_ram_gib:.1} GiB RAM ({speed_note})"),
    }
}

fn is_cpu_sweet_spot(primary_bytes: u64, param_hint: &str, ram_avail: u64, threads: usize) -> bool {
    let p = param_hint.to_ascii_lowercase();
    if ram_avail < 3_600 * MIB {
        primary_bytes <= 900 * MIB || p.starts_with("0.5") || p.starts_with("0.6")
    } else if ram_avail < 8_500 * MIB {
        (800 * MIB..=2_100 * MIB).contains(&primary_bytes)
            || p.starts_with("1.5")
            || p.starts_with("1.7")
    } else if ram_avail < 18_000 * MIB || threads < 6 {
        (1_800 * MIB..=3_600 * MIB).contains(&primary_bytes)
            || p.starts_with("3b")
            || p.starts_with("4b")
    } else {
        (3_800 * MIB..=6_800 * MIB).contains(&primary_bytes)
            || p.starts_with("7b")
            || p.starts_with("8b")
    }
}

/// Resolve GPU pipeline topology using live per-GPU VRAM instead of a fixed `26 GiB` constant.
pub fn resolve_gpu_topology_for_hardware(
    explicit_gpus: Option<&str>,
    env_cuda_visible: Option<&str>,
    primary_gguf_bytes: u64,
    hw: &HardwareProfile,
) -> GpuTopology {
    if explicit_gpus.map(|s| !s.trim().is_empty()).unwrap_or(false)
        || env_cuda_visible.map(|s| !s.trim().is_empty()).unwrap_or(false)
    {
        return resolve_gpu_topology(explicit_gpus, env_cuda_visible, hw.gpus.len());
    }
    if primary_gguf_bytes > 0 {
        let fit = evaluate_model_fit(primary_gguf_bytes, 0, true, "", hw);
        if let Some(topo) = fit.recommended_topology {
            return topo;
        }
    }
    let sm = hw.sm120_gpus();
    if !sm.is_empty() {
        return match sm.len() {
            1 => GpuTopology::Single {
                cuda_visible: sm[0].index.to_string(),
            },
            2 => GpuTopology::Dual {
                cuda_visible: format!("{},{}", sm[0].index, sm[1].index),
            },
            _ => GpuTopology::Tri {
                cuda_visible: format!("{},{},{}", sm[0].index, sm[1].index, sm[2].index),
            },
        };
    }
    resolve_gpu_topology(None, None, hw.gpus.len())
}

/// Hardware-aware model selector for CPU or GPU mode (respects free RAM and per-card VRAM).
pub fn select_best_model_for_hardware(
    candidates: &[DiscoveredModel],
    prefer_gpu: bool,
    hw: &HardwareProfile,
) -> Option<DiscoveredModel> {
    if prefer_gpu {
        let mut runnable: Vec<(&DiscoveredModel, ModelFit)> = candidates
            .iter()
            .filter(|m| m.is_gpu_compatible())
            .map(|m| {
                let ple = detect_companion_ple_bytes(&m.path);
                let fit = evaluate_model_fit(m.file_bytes, ple, true, "", hw);
                (m, fit)
            })
            .filter(|(_, fit)| fit.tier.is_runnable())
            .collect();
        if runnable.is_empty() {
            return None;
        }
        runnable.sort_by_key(|(m, fit)| {
            let name_low = m.display_name.to_ascii_lowercase();
            let gen_rank: u8 = if name_low.starts_with("qwen4") {
                0
            } else if name_low.contains("merged") {
                1
            } else {
                2
            };
            (
                fit.tier,
                gen_rank,
                quant_pref_rank(&m.quant_hint),
                Reverse(m.file_bytes),
                m.display_name.clone(),
            )
        });
        runnable.first().map(|(m, _)| (*m).clone())
    } else {
        let ram_avail = hw.effective_ram_avail_bytes();
        let mut runnable: Vec<(&DiscoveredModel, ModelFit, String)> = candidates
            .iter()
            .filter(|m| m.is_cpu_compatible())
            .map(|m| {
                let p = infer_param_label(&m.display_name, m.file_bytes);
                let fit = evaluate_model_fit(m.file_bytes, 0, false, &p, hw);
                (m, fit, p)
            })
            .filter(|(_, fit, _)| fit.tier.is_runnable())
            .collect();
        if runnable.is_empty() {
            // Extreme low-RAM fallback: pick smallest CPU model if none passed comfortable threshold.
            return candidates
                .iter()
                .filter(|m| m.is_cpu_compatible())
                .min_by_key(|m| m.file_bytes)
                .cloned();
        }
        runnable.sort_by_key(|(m, fit, param)| {
            let sweet = is_cpu_sweet_spot(m.file_bytes, param, ram_avail, hw.logical_threads);
            let tier_rank: u8 = if sweet {
                0
            } else if fit.tier == FitTier::Fits && m.file_bytes <= 7 * GIB {
                1
            } else if fit.tier == FitTier::Fits {
                2
            } else {
                3
            };
            let gen_rank: u8 = if m.arch == "qwen3" { 0 } else { 1 };
            (
                tier_rank,
                quant_pref_rank(&m.quant_hint),
                gen_rank,
                Reverse(m.file_bytes),
                m.display_name.clone(),
            )
        });
        runnable.first().map(|(m, _, _)| (*m).clone())
    }
}

/// Pick the default CPU model honoring standard directory tier priority (`models-env` > `xdg-cache` > `home-models` > `tmp-fallback`).
pub fn select_default_cpu_model_tiered(
    models: &[DiscoveredModel],
    hw: &HardwareProfile,
) -> Option<DiscoveredModel> {
    for tier in [
        "explicit",
        "CRUCIBLE_MODEL",
        "models-env",
        "xdg-cache",
        "xdg-data",
        "home-models",
        "tmp-fallback",
    ] {
        let slice: Vec<DiscoveredModel> =
            models.iter().filter(|m| m.source == tier).cloned().collect();
        if let Some(best) = select_best_model_for_hardware(&slice, false, hw) {
            return Some(best);
        }
    }
    select_best_model_for_hardware(models, false, hw)
}
/// Choose the single best installed model AND backend (`gpu` if `sm_120` + GPU model fits, else `cpu`).
pub fn auto_select_model_and_backend(
    candidates: &[DiscoveredModel],
    hw: &HardwareProfile,
) -> Option<(DiscoveredModel, bool)> {
    if hw.can_run_gpu_engine() {
        if let Some(gpu_m) = select_best_model_for_hardware(candidates, true, hw) {
            return Some((gpu_m, true));
        }
    }
    select_default_cpu_model_tiered(candidates, hw).map(|m| (m, false))
}

fn quant_pref_rank(q: &str) -> u8 {
    match q {
        "q4_k" => 0,
        "q5_k" => 1,
        "q6_k" => 2,
        "q8_k" | "q8_0" => 3,
        "q5_1" => 4,
        "q5_0" => 5,
        "q4_0" => 6,
        _ => 7,
    }
}

/// Detect companion shard-2 (`-00002-of-*`) size on disk when present.
pub fn detect_companion_ple_bytes(primary_path: &Path) -> u64 {
    split_shard2_candidate(primary_path)
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Infer a human-readable parameter count label from a model name or byte size.
pub fn infer_param_label(display_name: &str, file_bytes: u64) -> String {
    let low = display_name.to_ascii_lowercase();
    for tag in [
        "125b", "35b-a3b", "35b", "32b", "14b", "8b", "7b", "4b", "3b", "1.7b", "1.5b", "0.6b",
        "0.5b",
    ] {
        if low.contains(tag) {
            return tag.to_ascii_uppercase();
        }
    }
    if file_bytes >= 80 * GIB {
        "125B".into()
    } else if file_bytes >= 20 * GIB {
        "35B".into()
    } else if file_bytes >= 7 * GIB {
        "14B".into()
    } else if file_bytes >= 3_800 * MIB {
        "7B".into()
    } else if file_bytes >= 1_800 * MIB {
        "3B".into()
    } else if file_bytes >= 850 * MIB {
        "1.5B".into()
    } else {
        "0.5B".into()
    }
}

/// Inspect all discovered local GGUF models and compute hardware fit for each.
pub fn inspect_installed_models(
    models: &[DiscoveredModel],
    hw: &HardwareProfile,
) -> Vec<InstalledModelReport> {
    models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let ple_bytes = detect_companion_ple_bytes(&m.path);
            let mut param_label = infer_param_label(&m.display_name, m.file_bytes);
            let mut n_layers = None;
            let mut n_experts = None;
            if let Ok(gguf) = GgufFile::open(&m.path) {
                if let Some(sl) = gguf
                    .metadata
                    .get("general.size_label")
                    .and_then(GgufValue::as_str)
                {
                    if !sl.trim().is_empty() {
                        param_label = sl.trim().to_string();
                    }
                }
                let blk_key = format!("{}.block_count", m.arch);
                let exp_key = format!("{}.expert_count", m.arch);
                n_layers = gguf
                    .metadata
                    .get(&blk_key)
                    .and_then(GgufValue::as_u64)
                    .map(|v| v as u32);
                n_experts = gguf
                    .metadata
                    .get(&exp_key)
                    .and_then(GgufValue::as_u64)
                    .map(|v| v as u32);
            }
            let fit = evaluate_model_fit(
                m.file_bytes,
                ple_bytes,
                m.is_gpu_compatible(),
                &param_label,
                hw,
            );
            InstalledModelReport {
                index: i + 1,
                model: m.clone(),
                ple_bytes,
                param_label,
                n_layers,
                n_experts,
                fit,
            }
        })
        .collect()
}

/// Format the full `crucible models` report (`installed` + `curated presets` for `hw`).
pub fn format_models_catalog_report(
    version: &str,
    models: &[DiscoveredModel],
    hw: &HardwareProfile,
    loaded_path: Option<&Path>,
    show_all_presets: bool,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("crucible {version} · hardware-aware Qwen model advisor\n"));
    for line in hw.format_summary_lines() {
        out.push_str(&line);
        out.push('\n');
    }

    let best_auto = auto_select_model_and_backend(models, hw);
    let best_cpu = select_default_cpu_model_tiered(models, hw);
    let best_gpu = if hw.can_run_gpu_engine() {
        select_best_model_for_hardware(models, true, hw)
    } else {
        None
    };

    if let Some((ref best_m, use_gpu)) = best_auto {
        let mode_flag = if use_gpu { " --gpu" } else { "" };
        out.push_str(&format!(
            "  recommended:  {} (`crucible{mode_flag}` or `crucible --auto`)\n",
            best_m.display_name
        ));
    }

    let reports = inspect_installed_models(models, hw);
    out.push('\n');
    if reports.is_empty() {
        out.push_str("Installed local models: 0 found\n");
        out.push_str("  Use `crucible pull <preset>` below to download a Qwen GGUF matched to this host.\n");
    } else {
        out.push_str(&format!(
            "Installed local models ({} discovered; select via `--model <# | name>` or `/model <# | name>`):\n",
            reports.len()
        ));
        for r in &reports {
            let mut badges = Vec::new();
            if loaded_path == Some(r.model.path.as_path()) {
                badges.push("loaded");
            }
            if best_auto.as_ref().map(|(b, _)| &b.path) == Some(&r.model.path) {
                badges.push("best-for-hw");
            }
            if best_cpu.as_ref().map(|b| &b.path) == Some(&r.model.path) {
                badges.push("default-cpu");
            }
            if best_gpu.as_ref().map(|b| &b.path) == Some(&r.model.path) {
                badges.push("default-gpu");
            }
            let badge_str = if badges.is_empty() {
                String::new()
            } else {
                format!(" [{}]", badges.join(", "))
            };
            let size_str = if r.ple_bytes > 0 {
                format!("{}+{} PLE", format_size(r.model.file_bytes), format_size(r.ple_bytes))
            } else {
                format_size(r.model.file_bytes)
            };
            out.push_str(&format!(
                "  #{:<2} {:<38} {:<4} {:<6} {:<18} {:<11} {}{}\n",
                r.index,
                truncate_label(&r.model.display_name, 38),
                r.fit.backend,
                r.model.quant_hint,
                size_str,
                r.fit.tier.label(),
                r.fit.note,
                badge_str
            ));
        }
    }

    out.push('\n');
    if show_all_presets {
        out.push_str("Curated Qwen GGUF catalog (`crucible pull <preset>`):\n");
    } else {
        out.push_str(
            "Recommended Qwen GGUF presets for this hardware (`crucible models --all` for full catalog):\n",
        );
    }

    for p in QWEN_CATALOG {
        let fit = evaluate_model_fit(p.primary_bytes, p.ple_bytes, p.is_gpu_arch(), p.params, hw);
        if !show_all_presets && !fit.tier.is_runnable() {
            continue;
        }
        let installed = is_preset_installed(p, models);
        let inst_tag = if installed { " [installed]" } else { "" };
        let dl_size = format_size(p.total_download_bytes());
        out.push_str(&format!(
            "  {:<19} {:<8} {:<10} {:>9}  {:<11} {}{}\n",
            p.id,
            p.params,
            p.quant,
            dl_size,
            fit.tier.label(),
            fit.note,
            inst_tag
        ));
        if !installed
            && (show_all_presets
                || fit.tier == FitTier::Optimal
                || fit.note.contains("CPU sweet spot"))
        {
            out.push_str(&format!(
                "      pull: crucible pull {}   # {}\n",
                p.id, p.summary
            ));
        }
    }
    out
}

fn is_preset_installed(preset: &QwenPreset, models: &[DiscoveredModel]) -> bool {
    let Some(first_file) = preset.files.first() else {
        return false;
    };
    let stem = Path::new(first_file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let clean_stem = stem.split("-00001-of-").next().unwrap_or(&stem);
    models
        .iter()
        .any(|m| m.display_name.eq_ignore_ascii_case(clean_stem))
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(2)).collect();
    out.push_str("..");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn mk_hw(ram_avail_mib: u64, gpus: Vec<GpuCardInfo>, cubin: bool) -> HardwareProfile {
        HardwareProfile {
            cpu_model: "Synthetic Test CPU".into(),
            logical_threads: 16,
            avx512_vnni: true,
            avx2: true,
            ram_total_mib: ram_avail_mib + 2048,
            ram_avail_mib,
            cgroup_mem_max_mib: None,
            gpus,
            cubin_available: cubin,
        }
    }

    fn mk_gpu(idx: u32, name: &str, vram_mib: u64, sm120: bool) -> GpuCardInfo {
        GpuCardInfo {
            index: idx,
            pci_bus_id: format!("0000:0{}:00.0", idx + 1),
            name: name.into(),
            vram_total_mib: vram_mib,
            vram_used_mib: 0,
            sm_120_capable: sm120,
            pcie_link_width: Some(16),
        }
    }

    fn mk_disc(name: &str, arch: &str, bytes: u64, quant: &str) -> DiscoveredModel {
        DiscoveredModel {
            path: PathBuf::from(format!("/models/{name}.gguf")),
            arch: arch.into(),
            file_bytes: bytes,
            display_name: name.into(),
            quant_hint: quant.into(),
            source: "test",
        }
    }

    #[test]
    fn hardware_advisor_scales_across_laptop_single_dual_and_tri_gpu_tiers() {
        let models = vec![
            mk_disc("qwen2.5-0.5b-instruct-q8_0", "qwen2", 645 * MIB, "q8_0"),
            mk_disc("qwen2.5-1.5b-q4_k_m", "qwen2", 1_080 * MIB, "q4_k"),
            mk_disc("Qwen3-8B-Q4_K_M", "qwen3", 5_150 * MIB, "q4_k"),
            mk_disc("Qwen3-32B-Q4_K_M", "qwen3", 20_275 * MIB, "q4_k"),
            mk_disc("Qwen4-35B-A3B-UD-Q4_K_XL", "qwen4exp", 23_572 * MIB, "q4_k"),
            mk_disc("Qwen4-35B-A3B-UD-Q8_K_XL", "qwen4exp", 38_656 * MIB, "q8_k"),
            mk_disc("Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged", "qwen4exp", 107_980 * MIB, "q4_k"),
        ];

        // 1. 3 GiB free RAM CPU-only ultraportable -> selects 0.5B CPU, rejects 8B/32B/GPU
        let hw_tiny = mk_hw(3_072, vec![], false);
        let (m_tiny, gpu_tiny) = auto_select_model_and_backend(&models, &hw_tiny).unwrap();
        assert!(!gpu_tiny);
        assert_eq!(m_tiny.display_name, "qwen2.5-0.5b-instruct-q8_0");

        // 2. 6 GiB free RAM CPU-only laptop -> selects 1.5B Q4_K_M CPU
        let hw_6g = mk_hw(6_144, vec![], false);
        let (m_6g, gpu_6g) = auto_select_model_and_backend(&models, &hw_6g).unwrap();
        assert!(!gpu_6g);
        assert_eq!(m_6g.display_name, "qwen2.5-1.5b-q4_k_m");

        // 3. 32 GiB free RAM + pre-Blackwell RTX 4090 (sm_89, not sm_120) -> honestly picks CPU Qwen3-8B!
        let hw_4090 = mk_hw(
            32_768,
            vec![mk_gpu(0, "NVIDIA GeForce RTX 4090", 24_564, false)],
            true,
        );
        assert!(!hw_4090.can_run_gpu_engine());
        let (m_4090, gpu_4090) = auto_select_model_and_backend(&models, &hw_4090).unwrap();
        assert!(!gpu_4090);
        assert_eq!(m_4090.display_name, "Qwen3-8B-Q4_K_M");

        // 4. 2x 16 GiB RTX 5080 (sm_120) -> Qwen4-Q4 does NOT fit on 1x 16 GiB, auto-routes to Dual (0,1)!
        let hw_dual_5080 = mk_hw(
            32_768,
            vec![
                mk_gpu(0, "NVIDIA GeForce RTX 5080", 16_303, true),
                mk_gpu(1, "NVIDIA GeForce RTX 5080", 16_303, true),
            ],
            true,
        );
        let (m_5080, gpu_5080) = auto_select_model_and_backend(&models, &hw_dual_5080).unwrap();
        assert!(gpu_5080);
        assert_eq!(m_5080.display_name, "Qwen4-35B-A3B-UD-Q4_K_XL");
        assert_eq!(
            resolve_gpu_topology_for_hardware(None, None, m_5080.file_bytes, &hw_dual_5080),
            GpuTopology::Dual {
                cuda_visible: "0,1".into()
            }
        );

        // 5. 3x 32 GiB RTX 5090 + 215 GiB RAM -> Qwen4-Q4 runs on Single (0), Qwen4-Q8 on Tri (0,1,2), 125B TightOffload on Tri (0,1,2)
        let hw_tri_5090 = mk_hw(
            220_000,
            vec![
                mk_gpu(0, "NVIDIA GeForce RTX 5090", 32_607, true),
                mk_gpu(1, "NVIDIA GeForce RTX 5090", 32_607, true),
                mk_gpu(2, "NVIDIA GeForce RTX 5090", 32_607, true),
            ],
            true,
        );
        let (m_5090, gpu_5090) = auto_select_model_and_backend(&models, &hw_tri_5090).unwrap();
        assert!(gpu_5090);
        assert_eq!(m_5090.display_name, "Qwen4-35B-A3B-UD-Q4_K_XL");
        assert_eq!(
            resolve_gpu_topology_for_hardware(None, None, 23_572 * MIB, &hw_tri_5090),
            GpuTopology::Single {
                cuda_visible: "0".into()
            }
        );
        assert_eq!(
            resolve_gpu_topology_for_hardware(None, None, 38_656 * MIB, &hw_tri_5090),
            GpuTopology::Tri {
                cuda_visible: "0,1,2".into()
            }
        );
        let fit_125b = evaluate_model_fit(107_980 * MIB, 0, true, "125B", &hw_tri_5090);
        assert_eq!(fit_125b.tier, FitTier::TightOffload);
        assert_eq!(
            fit_125b.recommended_topology,
            Some(GpuTopology::Tri {
                cuda_visible: "0,1,2".into()
            })
        );
    }

    #[test]
    fn preset_lookup_and_dry_run_pull_plan_cover_single_and_multishard_ggufs() {
        let hw = mk_hw(
            64_000,
            vec![mk_gpu(0, "NVIDIA GeForce RTX 5090", 32_607, true)],
            true,
        );
        let tmp = env::temp_dir().join(format!("crucible-v45-pull-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        // 1. Multi-shard Qwen4-35B-A3B preset resolves both shard-1 and shard-2 URLs!
        let plan_q4 = build_pull_plan("qwen4", Some(&tmp), &hw).unwrap();
        assert_eq!(plan_q4.label, "qwen4-35b-a3b-q4");
        assert_eq!(plan_q4.items.len(), 2);
        assert!(plan_q4.items[0].url.contains("00001-of-00002.gguf"));
        assert!(plan_q4.items[1].url.contains("00002-of-00002.gguf"));
        assert_eq!(
            plan_q4.fit.as_ref().map(|f| f.tier),
            Some(FitTier::Optimal)
        );

        // 2. Shorthand CPU preset `8b` resolves Qwen3-8B
        let plan_8b = build_pull_plan("8b", Some(&tmp), &hw).unwrap();
        assert_eq!(plan_8b.label, "qwen3-8b");
        assert_eq!(plan_8b.items.len(), 1);
        assert!(plan_8b.items[0].url.ends_with("/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf"));

        // 3. Explicit org/repo:file.gguf syntax works for custom Qwen checkpoints
        let plan_custom =
            build_pull_plan("Qwen/Qwen2.5-7B-Instruct-GGUF:qwen2.5-7b-instruct-q4_k_m.gguf", Some(&tmp), &hw)
                .unwrap();
        assert_eq!(plan_custom.items.len(), 1);
        assert!(plan_custom.items[0]
            .url
            .contains("Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf"));
    }
}
