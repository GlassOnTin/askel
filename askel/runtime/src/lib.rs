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

/// Read `ASKEL_<suffix>` first, falling back to `CRUCIBLE_<suffix>` during transition.
pub fn askel_env(suffix: &str) -> Result<String, std::env::VarError> {
    let primary = format!("ASKEL_{suffix}");
    match std::env::var(&primary) {
        Ok(v) => Ok(v),
        Err(_) => std::env::var(format!("CRUCIBLE_{suffix}")),
    }
}

/// Read `ASKEL_<suffix>` (`OsString`) first, falling back to `CRUCIBLE_<suffix>`.
pub fn askel_env_os(suffix: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(format!("ASKEL_{suffix}"))
        .or_else(|| std::env::var_os(format!("CRUCIBLE_{suffix}")))
}
