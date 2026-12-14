// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Authoritative `askel-engine` GPU inference library.
//!
//! Single shared source of truth for the `sm_120` `Qwen3.8-Flash-Next` (`125B` hybrid
//! `36×SSM + 12×KV` MoE) engine, split along real ownership invariants:
//! - [`cuda_driver`]: runtime `dlopen("libcuda.so.1")` wrapper & RAII GPU buffers/graphs
//! - [`state_tree`]: hybrid `36×SSM + 12×KV` CoW branch tree, `GpuSlabPool`, tiered GDDR7<->DDR5 KV paging, and [`state_tree::CowStateApi`]
//! - [`engine`]: single-GPU `sm_120` weights, scratch allocation, and kernel dispatch
//! - [`prefill`]: batched prompt-chunk prefill (`B <= 1024`), batched SSM/QSA, and grouped CPU MoE
//! - [`decode`]: `K=1` decode, `K=2` `MTP` draft/verify, USB4 hot-cache promotions, and `blk.47` LoRA
//! - [`graph_exec`]: static `CUgraphExec` capture and indirect pointer-table replay
//! - [`dual_engine`]: dual-5090 pipeline-parallel engine (`01:00.0` + `19:00.0`)
//! - [`hot_cache`]: GPU-resident hot-expert LRU cache & slot lookup table
//! - [`moe_pool`]: spin-then-park `AVX-512 VNNI` / `FP32` CPU MoE worker pool
//! - [`paged_kv`]: `262k` native / `1M`-scalable paged `FP16` KV math & QSA Top-2048 selector
//! - [`prefix_cache`]: `O(1)` CoW `36×SSM + 12×KV` LRU prefix session cache

#[allow(dead_code)]
pub mod cuda_driver;
#[allow(dead_code)]
pub mod decode;
#[allow(dead_code)]
pub mod dual_engine;
#[allow(dead_code)]
pub mod engine;
#[allow(dead_code)]
pub mod graph_exec;
#[allow(dead_code)]
pub mod hot_cache;
pub mod kv_block_planner;
#[allow(dead_code)]
pub(crate) mod kernels;
pub mod mmproj;
pub mod unlimited_svg;
#[allow(dead_code)]
pub mod moe_pool;
pub mod nvml;
pub mod paged_kv;
#[allow(dead_code)]
pub mod prefill;
pub mod prefix_cache;
pub mod qwen4_loader;
#[allow(dead_code)]
pub mod state_tree;
#[allow(dead_code)]
pub mod tri_engine;
