//! Self-contained, zero-dependency, `#![forbid(unsafe_code)]` embeddable Velum core.
//!
//! All modules inside `velum_core` depend ONLY on `std` and sibling `super::*` modules
//! so this directory can be copied verbatim into standalone sibling crates (`Mnema`,
//! `Atlas`, etc.) and cryptographically verified via `velum embed-check`.

pub mod compact;
pub mod crypto;
pub mod deflate;
pub mod deflate_ooxml;
pub mod deflate_pdf;
pub mod deflate_zip;
pub mod fence;
pub mod git_config;
pub mod git_union;
pub mod health;
pub mod http;
pub mod http_parse;
pub mod json;
pub mod json_parse;
pub mod mcp;
pub mod mcp_dispatch;
pub mod os_tools;
pub mod os_tools_resolve;
pub mod privacy;
pub mod privacy_context;
pub mod privacy_context_eval;
pub mod privacy_pem;
pub mod privacy_placeholders;
pub mod privacy_tokens;
pub mod privacy_tokens_helpers;
pub mod privacy_tokens_more;
pub mod privacy_tokens_prefixes;
pub mod privacy_tokens_urls;
pub mod root;
pub mod ssrf;
pub mod stamp;
pub mod toml;
pub mod toml_parse;
pub mod toml_scalar;
pub mod unicode;
pub mod unicode_nfkc;
pub mod unicode_tables;
