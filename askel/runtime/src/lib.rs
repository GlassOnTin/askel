// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel Horizon 3 Resident Runtime (`askel-runtime`).
//!
//! Combines content-addressed CoW Hybrid KV+SSM State Trees ("KV-Cache Apps"),
//! tiered `mmap(MADV_HUGEPAGE)` + async NVMe slabs, targeted AVX-512 grammar logit masking,
//! in-loop `W^X` `WASIp2` sandboxing, a Four-Tier Consent Ladder, and a native Streamable HTTP
//! `MCP` server + uniform `list_bridges` external organ registry.

pub mod bridge;
pub mod consent;
pub mod gguf;
pub mod grammar;
pub mod io_uring;
#[cfg(unix)]
pub mod kv_nvme;
pub mod kv_transport;
pub mod mcp_server;
pub mod quant_k;
pub mod qwen4_block;
pub mod qwen4_full;
pub mod qwen_engine;
pub mod remote_limb;
pub mod sandbox;
pub mod sha256;
pub mod sigil;
pub mod simd_tok;
pub mod slab;
pub mod state_tree;
pub mod studio_ui;
pub mod taint;
pub mod v10_verify;
pub mod v11_verify;
pub mod v18_verify;
pub mod v19_verify;
pub mod v20_verify;
pub mod v9_verify;
pub mod vulkan_compute;
pub mod vulkan_qwen4;
pub mod vulkan_spirv;
pub mod vulkan_spirv_quant;

#[cfg(test)]
mod parser_fuzz_tests;

/// Read `ASKEL_<suffix>` from the process environment.
pub fn askel_env(suffix: &str) -> Result<String, std::env::VarError> {
    std::env::var(format!("ASKEL_{suffix}"))
}

/// Read `ASKEL_<suffix>` (`OsString`) from the process environment.
pub fn askel_env_os(suffix: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(format!("ASKEL_{suffix}"))
}
