//! Lean compact JSON formatting and per-hit / total-response character caps for Mnema MCP
//! recall outputs (finding 8), plus pure-`std` ISO-8601 / epoch timestamp parsing (finding 7).

use crate::types::RecallHit;
use crate::velum::compact::{shape_json_items, CompactConfig};
use crate::velum::json::JsonValue;

/// Maximum characters of a single recall hit's `content` returned in compact MCP output.
pub const MAX_HIT_CONTENT_CHARS: usize = 600;
/// Default compact JSON byte budget (`<= 3 KiB`) matching suite inline MCP budgets.
pub const DEFAULT_COMPACT_MAX_BYTES: usize = 3072;
/// Maximum total UTF-8 characters for legacy/pack-capped recall payloads.
pub const DEFAULT_MAX_RESPONSE_CHARS: usize = 12_000;

/// Parse an optional timestamp from `primary` or `alias` JSON key: accepts epoch ms (integer or
/// numeric string) or ISO-8601 UTC date/datetime (`YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS[Z|±HH:MM]`).
pub fn opt_timestamp_ms(
    args: &JsonValue,
    primary: &str,
    alias: Option<&str>,
) -> Result<Option<i64>, String> {
    let primary_val = match args.get(primary) {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(parse_timestamp_json(v, primary)?),
    };
    let alias_val = match alias.and_then(|a| args.get(a).map(|v| (a, v))) {
        None | Some((_, JsonValue::Null)) => None,
        Some((a, v)) => Some(parse_timestamp_json(v, a)?),
    };
    Ok(primary_val.or(alias_val))
}

/// Parse a JSON value as a timestamp in epoch milliseconds.
pub fn parse_timestamp_json(val: &JsonValue, param: &str) -> Result<i64, String> {
    match val {
        JsonValue::Int(ms) => Ok(*ms),
        JsonValue::Str(s) => parse_timestamp_str(s, param),
        _ => Err(format!(
            "invalid parameter '{param}': expected epoch milliseconds (integer) or ISO-8601 timestamp (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ)"
        )),
    }
}

/// Parse a CLI/JSON timestamp string: epoch milliseconds or ISO-8601 (`YYYY-MM-DD`,
/// `YYYY-MM-DDTHH:MM:SSZ`, `YYYY-MM-DDTHH:MM:SS.fffZ`, or `±HH:MM` offset).
pub fn parse_timestamp_str(raw: &str, param: &str) -> Result<i64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(format!(
            "invalid parameter '{param}': empty timestamp (expected epoch milliseconds or YYYY-MM-DD / YYYY-MM-DDTHH:MM:SSZ)"
        ));
    }
    if let Ok(ms) = s.parse::<i64>() {
        return Ok(ms);
    }
    parse_iso8601_to_ms(s).ok_or_else(|| {
        format!(
            "invalid parameter '{param}' ('{s}'): expected epoch milliseconds (integer) or ISO-8601 timestamp (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ)"
        )
    })
}

fn parse_iso8601_to_ms(s: &str) -> Option<i64> {
    if !s.is_ascii() {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes.len() < 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    let day: u32 = s[8..10].parse().ok()?;
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if bytes.len() == 10 {
        return days.checked_mul(86_400_000);
    }
    if bytes[10] != b'T' && bytes[10] != b't' && bytes[10] != b' ' {
        return None;
    }
    let rest = &s[11..];
    if rest.len() < 8 {
        return None;
    }
    let rb = rest.as_bytes();
    if rb[2] != b':' || rb[5] != b':' {
        return None;
    }
    let hour: i64 = rest[0..2].parse().ok()?;
    let min: i64 = rest[3..5].parse().ok()?;
    let sec: i64 = rest[6..8].parse().ok()?;
    if !(0..=23).contains(&hour) || !(0..=59).contains(&min) || !(0..=59).contains(&sec) {
        return None;
    }
    let mut tail = &rest[8..];
    let mut millis: i64 = 0;
    if let Some(after_dot) = tail.strip_prefix('.') {
        let digits_len = after_dot.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len == 0 {
            return None;
        }
        let frac = &after_dot[..digits_len];
        millis = match frac.len() {
            1 => frac.parse::<i64>().ok()? * 100,
            2 => frac.parse::<i64>().ok()? * 10,
            _ => frac[..3].parse::<i64>().ok()?,
        };
        tail = &after_dot[digits_len..];
    }
    let offset_secs: i64 = if tail.is_empty() || tail == "Z" || tail == "z" {
        0
    } else if (tail.starts_with('+') || tail.starts_with('-')) && tail.len() == 6 {
        let sign = if tail.starts_with('+') { 1 } else { -1 };
        if tail.as_bytes()[3] != b':' {
            return None;
        }
        let oh: i64 = tail[1..3].parse().ok()?;
        let om: i64 = tail[4..6].parse().ok()?;
        if !(0..=23).contains(&oh) || !(0..=59).contains(&om) {
            return None;
        }
        sign * (oh * 3600 + om * 60)
    } else {
        return None;
    };

    let total_secs = days
        .checked_mul(86_400)?
        .checked_add(hour * 3600 + min * 60 + sec)?
        .checked_sub(offset_secs)?;
    total_secs.checked_mul(1000)?.checked_add(millis)
}

fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-date to days-since-1970-01-01 formula.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Truncate `s` cleanly to at most `max_chars` Unicode scalar values, appending a marker when cut.
pub fn cap_chars(s: &str, max_chars: usize) -> (String, bool) {
    let mut iter = s.chars();
    let head: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        (format!("{head}... [truncated]"), true)
    } else {
        (head, false)
    }
}

/// Render a compact JSON representation of a [`RecallHit`] omitting `null` fields and capping text.
pub fn hit_to_compact_json(hit: &RecallHit, max_hit_chars: usize) -> JsonValue {
    let (content, clipped) = cap_chars(&hit.content, max_hit_chars);
    let rounded_score = (hit.score * 10_000.0).round() / 10_000.0;
    let mut fields: Vec<(&str, JsonValue)> = vec![
        ("id", JsonValue::Str(hit.id.clone())),
        ("content", JsonValue::Str(content)),
        ("score", JsonValue::Float(rounded_score)),
        ("match_mode", JsonValue::Str(hit.match_mode.clone())),
        ("source_store", JsonValue::Str(hit.source_store.clone())),
    ];
    if clipped {
        fields.push(("truncated", JsonValue::Bool(true)));
    }
    if let Some(ref p) = hit.project {
        fields.push(("project", JsonValue::Str(p.clone())));
    }
    if let Some(ref c) = hit.canonical_ref {
        fields.push(("canonical_ref", JsonValue::Str(c.clone())));
    }
    if let Some(ref tool) = hit.authoritative_tool {
        fields.push(("authoritative_tool", JsonValue::Str(tool.clone())));
    }
    if let Some(ref r) = hit.room {
        fields.push(("room", JsonValue::Str(r.clone())));
    }
    if let Some(ref mt) = hit.memory_type {
        fields.push(("memory_type", JsonValue::Str(mt.clone())));
    }
    if hit.deprecated {
        fields.push(("deprecated", JsonValue::Bool(true)));
    }
    if let Some(ref exp) = hit.explanation {
        fields.push(("explanation", JsonValue::Str(exp.clone())));
    }
    if let Some(ref enr) = hit.enrichment {
        let (capped_enr, _) = cap_chars(enr, 300);
        fields.push(("enrichment", JsonValue::Str(capped_enr)));
    }
    JsonValue::object(fields)
}

/// Assemble a compact JSON recall response strictly bounded by `velum::compact` when
/// `verbose == false` (emitting `truncated_count` and `verbose_hint` on truncation), or
/// full unclipped output when `verbose == true`.
pub fn format_compact_recall_json_with_verbose(
    strategy: &str,
    hits: &[RecallHit],
    why_empty: Option<&str>,
    max_hit_chars: usize,
    max_total_bytes: usize,
    verbose: bool,
) -> String {
    let items: Vec<JsonValue> = hits
        .iter()
        .map(|h| {
            if verbose {
                h.to_json()
            } else {
                hit_to_compact_json(h, max_hit_chars)
            }
        })
        .collect();

    let mut base: Vec<(&str, JsonValue)> = vec![
        ("strategy", JsonValue::Str(strategy.to_string())),
        ("count", JsonValue::Int(items.len() as i64)),
    ];
    if hits.is_empty() {
        if let Some(why) = why_empty {
            base.push(("why_empty", JsonValue::Str(why.to_string())));
        }
    }

    let cfg = if verbose {
        CompactConfig::verbose()
    } else {
        CompactConfig::compact(max_total_bytes)
    };
    let mut shaped = shape_json_items(base, "hits", items, &cfg);
    if shaped.truncated {
        if let Some(kept) = shaped
            .value
            .get("hits")
            .and_then(JsonValue::as_array)
            .map(<[_]>::len)
        {
            // Always update `count` to match the returned `hits` array length
            // (`kept <= hits.len()`, so digit length never grows).
            shaped.value.set_key("count", JsonValue::Int(kept as i64));
            let base_consistent = shaped.value.to_json_string();
            let mut enriched = shaped.value.clone();
            enriched.set_key("truncated", JsonValue::Bool(true));
            enriched.set_key("total_hits", JsonValue::Int(hits.len() as i64));
            let enriched_ser = enriched.to_json_string();
            if enriched_ser.len() <= max_total_bytes {
                return enriched_ser;
            }
            return base_consistent;
        }
    }
    shaped.serialized
}

/// Assemble a compact JSON recall response capped per-hit and in total bytes, including
/// `why_empty` whenever `hits` is empty.
pub fn format_compact_recall_json(
    strategy: &str,
    hits: &[RecallHit],
    why_empty: Option<&str>,
    max_hit_chars: usize,
    max_total_chars: usize,
) -> String {
    format_compact_recall_json_with_verbose(
        strategy,
        hits,
        why_empty,
        max_hit_chars,
        max_total_chars,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_recall_caps_hit_and_total_output() {
        let huge = "x".repeat(35_000);
        let hits: Vec<RecallHit> = (0..30)
            .map(|i| RecallHit {
                id: format!("id-{i}"),
                content: huge.clone(),
                score: 0.9,
                raw_vector_sim: 0.9,
                bm25_score: 5.0,
                fuzzy_score: 0.0,
                match_mode: "hybrid".into(),
                source_store: "relatum".into(),
                project: Some("demo".into()),
                canonical_ref: Some(format!("relatum:demo:r{i}")),
                authoritative_tool: Some("relatum_get".into()),
                room: None,
                memory_type: None,
                created_at_ms: 1000,
                deprecated: false,
                explanation: None,
                enrichment: None,
            })
            .collect();
        let out = format_compact_recall_json(
            "hybrid",
            &hits,
            None,
            MAX_HIT_CONTENT_CHARS,
            DEFAULT_MAX_RESPONSE_CHARS,
        );
        assert!(out.len() <= DEFAULT_MAX_RESPONSE_CHARS + 200);
        assert!(
            !out.contains('\n'),
            "compact JSON must not be pretty-printed"
        );
        assert!(out.contains("truncated"));
    }
}
