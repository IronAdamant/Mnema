//! Strict parameter validation for Mnema MCP and HTTP surfaces (finding 7).
//!
//! Refuses unknown/misspelt parameters, missing required fields, wrong JSON types
//! (e.g. `tombstone: "yes"`), and malformed timestamps with clear errors naming the
//! parameter and the form it takes.

use std::collections::BTreeMap;

use crate::config::MnemaConfig;
use crate::memory::RememberRequest;
use crate::types::{
    AuthorType, EdgeType, LinkInput, MemoryType, RecallQuery, RecallStrategy, SourceType, TrustTier,
};
use crate::velum::json::JsonValue;

pub use crate::mcp_format::{
    cap_chars, format_compact_recall_json, format_compact_recall_json_with_verbose,
    hit_to_compact_json, opt_timestamp_ms, parse_timestamp_json, parse_timestamp_str,
    DEFAULT_COMPACT_MAX_BYTES, DEFAULT_MAX_RESPONSE_CHARS, MAX_HIT_CONTENT_CHARS,
};

/// Known valid `sources` names for `mnema_recall`.
pub const VALID_SOURCES: &[&str] = &[
    "memory",
    "docs",
    "doc",
    "all_tools",
    "all",
    "relatum",
    "libellus",
    "wikifier",
    "trammel",
    "adsertio",
    "atlas",
];

/// Ensure `args` is a JSON object (or null) and contains no keys outside `allowed`.
pub fn reject_unknown_params(
    args: &JsonValue,
    tool_name: &str,
    allowed: &[&str],
) -> Result<(), String> {
    match args {
        JsonValue::Null => Ok(()),
        JsonValue::Object(entries) => {
            for (k, _) in entries {
                if !allowed.contains(&k.as_str()) {
                    return Err(format!(
                        "unknown parameter '{k}' for {tool_name}; valid parameters: {}",
                        allowed.join(", ")
                    ));
                }
            }
            Ok(())
        }
        _ => Err(format!(
            "invalid arguments for {tool_name}: expected a JSON object"
        )),
    }
}

/// Extract a required non-empty string parameter.
pub fn req_nonempty_str<'a>(args: &'a JsonValue, name: &str) -> Result<&'a str, String> {
    match args.get(name) {
        None | Some(JsonValue::Null) => Err(format!(
            "missing required parameter '{name}' (expected a non-empty string)"
        )),
        Some(JsonValue::Str(s)) if !s.trim().is_empty() => Ok(s.as_str()),
        Some(JsonValue::Str(_)) => Err(format!(
            "invalid parameter '{name}': must be a non-empty string"
        )),
        Some(_) => Err(format!(
            "invalid parameter '{name}': expected a non-empty string"
        )),
    }
}

/// Extract an optional string parameter, rejecting non-string values.
pub fn opt_str<'a>(args: &'a JsonValue, name: &str) -> Result<Option<&'a str>, String> {
    match args.get(name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Str(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(format!("invalid parameter '{name}': expected a string")),
    }
}

/// Extract an optional boolean parameter, rejecting strings such as `"yes"` or numbers.
pub fn opt_bool(args: &JsonValue, name: &str) -> Result<Option<bool>, String> {
    match args.get(name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!(
            "invalid parameter '{name}': expected a boolean (true or false)"
        )),
    }
}

/// Extract an optional non-negative integer parameter within `[min, max]`.
pub fn opt_usize_range(
    args: &JsonValue,
    name: &str,
    min: usize,
    max: usize,
) -> Result<Option<usize>, String> {
    match args.get(name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Int(n)) if *n >= 0 => Ok(Some((*n as usize).clamp(min, max))),
        Some(_) => Err(format!(
            "invalid parameter '{name}': expected a non-negative integer ({min}..={max})"
        )),
    }
}

/// Extract an optional finite floating-point number within `[min, max]`.
pub fn opt_f64_range(
    args: &JsonValue,
    name: &str,
    min: f64,
    max: f64,
) -> Result<Option<f64>, String> {
    match args.get(name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && f >= min && f <= max => Ok(Some(f)),
            _ => Err(format!(
                "invalid parameter '{name}': expected a finite number in [{min}, {max}]"
            )),
        },
    }
}

/// Extract an optional list of strings (accepts JSON array of strings or comma-separated string).
pub fn opt_string_list(args: &JsonValue, name: &str) -> Result<Vec<String>, String> {
    match args.get(name) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err(format!(
                        "invalid parameter '{name}': every element must be a string"
                    ));
                };
                let t = s.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
            }
            Ok(out)
        }
        Some(JsonValue::Str(s)) => Ok(s
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(ToString::to_string)
            .collect()),
        Some(_) => Err(format!(
            "invalid parameter '{name}': expected an array of strings or comma-separated string"
        )),
    }
}

/// Validate an explicit list of recall source names against `VALID_SOURCES`.
pub fn validate_sources(sources: &[String]) -> Result<(), String> {
    for src in sources {
        let lc = src.to_ascii_lowercase();
        if !VALID_SOURCES.contains(&lc.as_str()) {
            return Err(format!(
                "invalid parameter 'sources' ('{src}'): expected one of {}",
                VALID_SOURCES.join(", ")
            ));
        }
    }
    Ok(())
}

/// Strict parser for `mnema_recall` (and HTTP `POST /recall`) arguments.
pub fn parse_recall_query_strict(
    v: &JsonValue,
    cfg: &MnemaConfig,
    tool_name: &str,
) -> Result<(RecallQuery, bool), String> {
    const ALLOWED: &[&str] = &[
        "query",
        "strategy",
        "sources",
        "project",
        "room",
        "tags",
        "limit",
        "fuzzy",
        "strict",
        "strict_floor",
        "at",
        "at_ms",
        "valid_at",
        "valid_at_ms",
        "diverse",
        "salience",
        "salience_override",
        "recency",
        "recency_override",
        "graph_rerank",
        "pack",
        "pack_budget",
        "budget",
        "exclude_ids",
        "explain",
        "enrich",
        "session_id",
        "project_root",
        "allow_home_root",
        "verbose",
    ];
    reject_unknown_params(v, tool_name, ALLOWED)?;

    let query_text = req_nonempty_str(v, "query")?.to_string();
    let mut q = RecallQuery {
        query: query_text,
        strict_floor: cfg.strict_floor,
        ..RecallQuery::default()
    };

    if let Some(s) = opt_str(v, "strategy")? {
        if !s.trim().is_empty() {
            q.strategy = Some(RecallStrategy::parse(s).ok_or_else(|| {
                format!(
                    "invalid parameter 'strategy' ('{s}'): expected one of vector, fusion, hybrid, bm25"
                )
            })?);
        }
    }

    let sources = opt_string_list(v, "sources")?;
    let explicit_sources = !sources.is_empty();
    if explicit_sources {
        validate_sources(&sources)?;
        q.sources = sources;
    }

    q.project = opt_str(v, "project")?.map(ToString::to_string);
    q.room = opt_str(v, "room")?.map(ToString::to_string);
    q.tags = opt_string_list(v, "tags")?;
    if let Some(lim) = opt_usize_range(v, "limit", 1, 500)? {
        q.limit = lim;
    }
    q.fuzzy = opt_bool(v, "fuzzy")?;
    if let Some(strict) = opt_bool(v, "strict")? {
        q.strict = strict;
    }
    if let Some(floor) = opt_f64_range(v, "strict_floor", 0.0, 1.0)? {
        q.strict_floor = floor;
    }
    q.at_ms = opt_timestamp_ms(v, "at_ms", Some("at"))?;
    q.valid_at_ms = opt_timestamp_ms(v, "valid_at_ms", Some("valid_at"))?;
    if let Some(div) = opt_bool(v, "diverse")? {
        q.diverse = div;
    }
    let salience_override = opt_f64_range(v, "salience_override", 0.0, 100.0)?;
    let salience_alias = opt_f64_range(v, "salience", 0.0, 100.0)?;
    q.salience_override = salience_override.or(salience_alias);
    let recency_override = opt_f64_range(v, "recency_override", 0.0, 100.0)?;
    let recency_alias = opt_f64_range(v, "recency", 0.0, 100.0)?;
    q.recency_override = recency_override.or(recency_alias);
    if let Some(gr) = opt_bool(v, "graph_rerank")? {
        q.graph_rerank = gr;
    }
    let pack_budget = opt_usize_range(v, "pack_budget", 1, 500_000)?;
    let pack_alias = opt_usize_range(v, "pack", 1, 500_000)?;
    let budget_alias = opt_usize_range(v, "budget", 1, 500_000)?;
    q.pack_budget = pack_budget.or(pack_alias).or(budget_alias);
    q.exclude_ids = opt_string_list(v, "exclude_ids")?;
    if let Some(exp) = opt_bool(v, "explain")? {
        q.explain = exp;
    }
    if let Some(enr) = opt_bool(v, "enrich")? {
        q.enrich = enr;
    }
    q.session_id = opt_str(v, "session_id")?.map(ToString::to_string);

    Ok((q, explicit_sources))
}

/// Strict parser for `mnema_remember` (and HTTP `POST /remember`).
/// When `is_agent_surface` is `true`, defaults `author_type` to `Agent` and `trust_tier` to `Observed`.
pub fn parse_remember_request_strict(
    v: &JsonValue,
    is_agent_surface: bool,
) -> Result<RememberRequest, String> {
    const ALLOWED: &[&str] = &[
        "content",
        "room",
        "tags",
        "metadata",
        "memory_type",
        "type",
        "importance",
        "pinned",
        "author",
        "author_type",
        "source",
        "source_type",
        "trust_tier",
        "valid_from_ms",
        "valid_until_ms",
        "external_ref",
        "links",
        "session_id",
        "project_root",
        "allow_home_root",
    ];
    reject_unknown_params(v, "mnema_remember", ALLOWED)?;

    let content = req_nonempty_str(v, "content")?.to_string();
    let room = opt_str(v, "room")?.map(ToString::to_string);
    let tags = opt_string_list(v, "tags")?;

    let mut metadata = BTreeMap::new();
    match v.get("metadata") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Object(entries)) => {
            for (k, val) in entries {
                if let Some(s) = val.as_str() {
                    metadata.insert(k.clone(), s.to_string());
                } else {
                    metadata.insert(k.clone(), val.to_json_string());
                }
            }
        }
        Some(_) => {
            return Err("invalid parameter 'metadata': expected a JSON object".to_string());
        }
    }

    let mt_raw = opt_str(v, "memory_type")?.or(opt_str(v, "type")?);
    let memory_type = match mt_raw {
        Some(s) => Some(MemoryType::parse(s).ok_or_else(|| {
            format!("invalid parameter 'memory_type' ('{s}'): expected decision|preference|insight|fact|reference|note|procedure|context|event")
        })?),
        None => None,
    };
    let importance = opt_f64_range(v, "importance", 0.0, 1.0)?;
    let pinned = opt_bool(v, "pinned")?.unwrap_or(false);
    let author = opt_str(v, "author")?.map(ToString::to_string);
    let author_type = match opt_str(v, "author_type")? {
        Some(s) => Some(AuthorType::parse(s).ok_or_else(|| {
            format!("invalid parameter 'author_type' ('{s}'): expected human|agent|system")
        })?),
        None if is_agent_surface => Some(AuthorType::Agent),
        None => None,
    };
    let source = opt_str(v, "source")?.map(ToString::to_string);
    let source_type = match opt_str(v, "source_type")? {
        Some(s) => Some(SourceType::parse(s).ok_or_else(|| {
            format!("invalid parameter 'source_type' ('{s}'): expected manual|session|capture|import|tandem")
        })?),
        None => None,
    };
    let trust_tier = match opt_str(v, "trust_tier")? {
        Some(s) => Some(TrustTier::parse(s).ok_or_else(|| {
            format!("invalid parameter 'trust_tier' ('{s}'): expected external|derived|consolidated|observed|direct")
        })?),
        None if is_agent_surface => Some(TrustTier::Observed),
        None => None,
    };
    let valid_from_ms = opt_timestamp_ms(v, "valid_from_ms", None)?;
    let valid_until_ms = opt_timestamp_ms(v, "valid_until_ms", None)?;
    let external_ref = opt_str(v, "external_ref")?.map(ToString::to_string);
    let session_id = opt_str(v, "session_id")?.map(ToString::to_string);

    let mut links = Vec::new();
    match v.get("links") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if !matches!(item, JsonValue::Object(_)) {
                    return Err(
                        "invalid parameter 'links': each entry must be a JSON object".to_string(),
                    );
                }
                reject_unknown_params(
                    item,
                    "mnema_remember.links[]",
                    &["target", "target_id", "edge_type", "type"],
                )?;
                let t1 = opt_str(item, "target")?;
                let t2 = opt_str(item, "target_id")?;
                let target = t1
                    .or(t2)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        "invalid parameter 'links': each entry must include a non-empty string 'target'"
                            .to_string()
                    })?
                    .to_string();
                let et1 = opt_str(item, "edge_type")?;
                let et2 = opt_str(item, "type")?;
                let et_str = et1.or(et2).unwrap_or("related_to");
                let edge_type = EdgeType::parse(et_str)
                    .ok_or_else(|| format!("invalid parameter 'links[].edge_type' ('{et_str}')"))?;
                links.push(LinkInput { target, edge_type });
            }
        }
        Some(_) => {
            return Err("invalid parameter 'links': expected an array of link objects".to_string());
        }
    }

    Ok(RememberRequest {
        content,
        room,
        tags,
        metadata,
        memory_type,
        importance,
        pinned,
        author,
        author_type,
        source,
        source_type,
        trust_tier,
        valid_from_ms,
        valid_until_ms,
        external_ref,
        links,
        session_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_at_missing_query_unknown_param_and_string_bool() {
        let cfg = MnemaConfig::verbatim_default(std::path::PathBuf::from("/tmp/m"));

        let err = parse_recall_query_strict(&JsonValue::object(vec![]), &cfg, "mnema_recall")
            .unwrap_err();
        assert!(err.contains("query"), "got: {err}");

        let bad_at = JsonValue::object(vec![
            ("query", JsonValue::Str("pool".into())),
            ("at", JsonValue::Str("not-a-time".into())),
        ]);
        let err = parse_recall_query_strict(&bad_at, &cfg, "mnema_recall").unwrap_err();
        assert!(err.contains("at"), "got: {err}");

        let good_at = JsonValue::object(vec![
            ("query", JsonValue::Str("pool".into())),
            ("at", JsonValue::Str("2026-12-01".into())),
        ]);
        let (q, _) = parse_recall_query_strict(&good_at, &cfg, "mnema_recall").unwrap();
        assert_eq!(q.at_ms, Some(1_796_083_200_000));

        let typo = JsonValue::object(vec![
            ("query", JsonValue::Str("pool".into())),
            ("limt", JsonValue::Int(5)),
        ]);
        let err = parse_recall_query_strict(&typo, &cfg, "mnema_recall").unwrap_err();
        assert!(err.contains("limt"), "got: {err}");

        let bad_bool = JsonValue::object(vec![("tombstone", JsonValue::Str("yes".into()))]);
        let err = opt_bool(&bad_bool, "tombstone").unwrap_err();
        assert!(
            err.contains("tombstone") && err.contains("boolean"),
            "got: {err}"
        );
    }

    #[test]
    fn agent_write_defaults_to_agent_author_and_observed_trust_tier() {
        let v = JsonValue::object(vec![(
            "content",
            JsonValue::Str("agent observation".into()),
        )]);
        let req = parse_remember_request_strict(&v, true).unwrap();
        assert_eq!(req.author_type, Some(AuthorType::Agent));
        assert_eq!(req.trust_tier, Some(TrustTier::Observed));
        assert!(req.trust_tier.unwrap() < TrustTier::Direct);
    }
}
