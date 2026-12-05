//! Library exports for `crucible-serve` (shared cleanly with `crucible-agent` and external
//! verification crate `crucible-verify`).

#[allow(dead_code)]
pub mod agent_loop;
pub mod cdrom_hw;
pub mod cli_ux;
pub mod context_mgmt;
pub mod cpu_mux;
pub mod git_worktree;
pub mod line_editor;
pub mod model_catalog;
#[allow(dead_code)]
pub mod protocol;
pub mod resident_tools;
pub mod sandbox_exec;
pub mod term_gfx;
pub mod wasm_orchestrator;
pub mod wasm_tool_store;
pub mod wasm_ui_server;
pub mod workspace_mux;
