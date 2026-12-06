//! Library exports for `crucible-serve` (shared cleanly with `crucible-agent` and external
//! verification crate `crucible-verify`).

#[allow(dead_code)]
pub mod agent_loop;
pub mod cli_ux;
pub mod context_mgmt;
pub mod cow_forge_fold;
pub mod cpu_mux;
pub mod cpu_snapshot;
pub mod git_worktree;
pub mod hw_bus;
pub(crate) mod hw_pcm;
pub(crate) mod hw_probe;
pub mod hw_setting;
pub(crate) mod hw_spec;
pub mod hw_trace;
pub mod line_editor;
pub mod model_catalog;
pub(crate) mod model_pull;
pub mod mux_types;
#[allow(dead_code)]
pub mod protocol;
pub mod resident_tools;
pub mod sandbox_exec;
pub mod term_gfx;
pub mod tour_doctor;
pub mod wasm_cartridge;
pub mod wasm_cas;
pub mod wasm_guest_shims;
pub mod wasm_io_pipe;
pub(crate) mod wasm_kernel_codegen;
pub mod wasm_laws;
pub mod wasm_orchestrator;
pub mod wasm_prelude_forge;
pub mod wasm_tool_store;
pub mod wasm_ui_server;
pub mod workspace_mux;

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
