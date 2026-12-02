//! Library exports for `crucible-serve` (shared cleanly with `crucible-agent` and external
//! verification crate `crucible-verify`).

#[allow(dead_code)]
pub mod agent_loop;
#[allow(dead_code)]
pub mod protocol;
pub mod sandbox_exec;
pub mod wasm_orchestrator;
pub mod workspace_mux;
