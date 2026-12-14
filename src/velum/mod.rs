//! Self-contained, zero-dependency, `#![forbid(unsafe_code)]` embeddable Velum core.
//!
//! All modules inside `velum_core` depend ONLY on `std` and sibling `super::*` modules
//! so this directory can be copied verbatim into standalone sibling crates (`Mnema`,
//! `Atlas`, etc.) and cryptographically verified via `velum embed-check`.

pub mod crypto;
pub mod deflate;
pub mod fence;
pub mod http;
pub mod json;
pub mod mcp;
pub mod os_tools;
pub mod privacy;
pub mod ssrf;
pub mod toml;
pub mod unicode;
