// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Shared verification helpers for `askel-v21-verify` through `askel-v27-verify`.
//! Kept strictly outside production `forge/askel-serve/` so the production runtime carries
//! zero legacy benchmark fixtures or trajectory emitters.

pub mod legacy_helpers;

pub fn home_str(rel: &str) -> String {
    let base = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    format!("{base}/{rel}")
}

pub fn home_static(rel: &str) -> &'static str {
    Box::leak(home_str(rel).into_boxed_str())
}
