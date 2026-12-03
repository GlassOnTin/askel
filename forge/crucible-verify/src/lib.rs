//! Shared verification helpers for `crucible-v21-verify` through `crucible-v27-verify`.
//! Kept strictly outside production `forge/crucible-serve/` so the production runtime carries
//! zero legacy benchmark fixtures or trajectory emitters.

pub mod legacy_helpers;
