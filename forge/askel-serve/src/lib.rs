// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Library exports for `askel-serve` (shared cleanly with `askel-agent` and external
//! verification crate `askel-verify`).

#[allow(dead_code)]
pub mod agent_loop;
pub mod cli_ux;
pub mod context_mgmt;
pub mod cow_forge_fold;
pub mod cpu_mux;
pub mod cpu_snapshot;
pub mod git_worktree;
pub mod hw_bus;
pub mod hw_bus_wire;
pub mod hw_gui;
pub mod hw_hailo;
pub(crate) mod hw_pcm;
pub(crate) mod hw_probe;
pub mod hw_setting;
pub(crate) mod hw_spec;
pub mod hw_trace;
pub mod hw_tty;
pub mod i18n;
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
pub mod wasm_imperative_codegen;
pub mod wasm_io_pipe;
pub(crate) mod wasm_kernel_codegen;
pub mod wasm_laws;
pub mod wasm_orchestrator;
pub mod wasm_prelude_forge;
pub mod wasm_static_codegen;
pub mod wasm_tool_store;
pub mod wasm_ui_server;
pub mod workspace_mux;

pub use askel_runtime::{askel_env, askel_env_os};
