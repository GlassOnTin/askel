//! Authoritative `crucible-engine` GPU inference library (`V20` consolidation).
//!
//! Single shared source of truth for the `sm_120` `Qwen3.8-Flash-Next` (`125B` hybrid
//! `36×SSM + 12×KV` MoE) engine:
//! - [`cuda_driver`]: runtime `dlopen("libcuda.so.1")` wrapper & RAII GPU buffers/graphs
//! - [`engine`]: single-GPU `sm_120` execution engine & `GpuSlabPool`
//! - [`dual_engine`]: dual-5090 pipeline-parallel engine (`01:00.0` + `19:00.0`)
//! - [`hot_cache`]: GPU-resident hot-expert LRU cache & slot lookup table
//! - [`moe_pool`]: 24-thread AVX-512 CPU MoE fallback pool for cold USB4 prefill misses
//! - [`prefix_cache`]: `O(1)` CoW `36×SSM + 12×KV` LRU prefix session cache

#[allow(dead_code)]
pub mod cuda_driver;
#[allow(dead_code)]
pub mod dual_engine;
#[allow(dead_code)]
pub mod engine;
#[allow(dead_code)]
pub mod hot_cache;
#[allow(dead_code)]
pub mod moe_pool;
pub mod paged_kv;
pub mod prefix_cache;
