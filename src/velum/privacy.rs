//! Linear-time 3-pass privacy and secret redaction scanner.
//!
//! Pure `std` implementation with zero external crates and zero `unsafe` code.
//! Designed to be copied verbatim inside `velum_core/` into sibling crates.
//!
//! Architecture:
//! - Invisible-character projection: scans an invisible-stripped view while mapping
//!   matched spans back to exact original UTF-8 byte offsets, neutralizing zero-width
//!   and bidi character insertion attacks without corrupting benign Unicode text.
//! - Pass 1 (`privacy_pem`): step-bounded linear-time PEM private key block scanner.
//! - Pass 2 (`privacy_tokens*`): single-pass O(N) prefix and structured scanner for 25
//!   whole-secret rules.
//! - Pass 3 (`privacy_context`, `privacy_placeholders`): context-aware assignment scanner
//!   with Shannon entropy floors, non-ASCII edge padding and glued-marker anti-bypass
//!   guards, and benign placeholder/code/UUID false-positive guards.

use std::error::Error;
use std::fmt;

use super::privacy_context::scan_context_assignments;
use super::privacy_pem::scan_pem_with_budget;
use super::privacy_tokens::scan_whole_secrets;
use super::unicode::is_invisible;

/// Operating mode for [`redact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivacyMode {
    /// Scan and replace detected secrets with `[REDACTED:<rule>]`.
    Redact,
    /// Scan and redact identical to [`PrivacyMode::Redact`], and set `rejected = true`
    /// whenever one or more findings are detected.
    Strict,
    /// Bypass scanning and return the input untouched.
    Off,
}

/// A single redacted secret span, indexed by UTF-8 byte offsets into the original input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactFinding {
    pub rule: String,
    pub start: usize,
    pub end: usize,
}

/// Result of running [`redact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactResult {
    pub text: String,
    pub findings: Vec<RedactFinding>,
    pub rejected: bool,
}

/// Fail-closed error returned when a safety or step budget is exceeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivacyError {
    pub message: String,
}

impl PrivacyError {
    pub(super) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for PrivacyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for PrivacyError {}

/// Static allowlist of exact rule names emitted by this module.
/// Used to keep `[REDACTED:<rule>]` markers idempotent while catching glued prefixes
/// (`[REDACTED...secret`) and arbitrary `[REDACTED:<smuggled_secret>]` bypasses.
pub(super) const KNOWN_RULES: &[&str] = &[
    "pem_private_key",
    "aws_access_key",
    "github_token",
    "gitlab_pat",
    "slack_token",
    "stripe_key",
    "openai_key",
    "anthropic_key",
    "google_api_key",
    "huggingface_token",
    "npm_token",
    "pypi_token",
    "twilio_key",
    "sendgrid_key",
    "jwt",
    "url_credentials",
    "discord_webhook",
    "discord_bot_token",
    "slack_webhook",
    "shopify_token",
    "linear_api_key",
    "supabase_secret",
    "bearer_token",
    "telegram_bot_token",
    "azure_storage_key",
    "hashicorp_vault_token",
    "context_password",
    "context_token",
    "context_secret",
    "context_key",
];

#[derive(Debug, Clone)]
pub(super) struct Span {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) rule: &'static str,
}

/// Invisible-stripped projection of `input` with O(1) mapping back to original byte spans.
enum CleanView<'a> {
    Borrowed(&'a str),
    Stripped {
        text: String,
        orig_byte_of: Vec<usize>,
    },
}

impl<'a> CleanView<'a> {
    fn build(input: &'a str) -> Self {
        let has_invisible = if input.is_ascii() {
            input
                .bytes()
                .any(|b| (b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r') || b == 0x7F)
        } else {
            input.chars().any(is_invisible)
        };
        if !has_invisible {
            return CleanView::Borrowed(input);
        }

        let mut text = String::with_capacity(input.len());
        let mut orig_byte_of = Vec::with_capacity(input.len());
        for (byte_idx, ch) in input.char_indices() {
            if !is_invisible(ch) {
                text.push(ch);
                let len = ch.len_utf8();
                for k in 0..len {
                    orig_byte_of.push(byte_idx + k);
                }
            }
        }
        CleanView::Stripped { text, orig_byte_of }
    }

    fn as_str(&self) -> &str {
        match self {
            CleanView::Borrowed(s) => s,
            CleanView::Stripped { text, .. } => text.as_str(),
        }
    }

    /// Map a non-empty UTF-8 span `[start, end)` in the clean view back to original byte offsets.
    fn map_span(&self, start: usize, end: usize) -> (usize, usize) {
        match self {
            CleanView::Borrowed(_) => (start, end),
            CleanView::Stripped { orig_byte_of, .. } => {
                debug_assert!(start < end && end <= orig_byte_of.len());
                let orig_start = orig_byte_of[start];
                let orig_end = orig_byte_of[end - 1] + 1;
                (orig_start, orig_end)
            }
        }
    }
}

/// Maximum number of rescan rounds after the initial pass to settle cascading matches.
///
/// One rescan is the normal case (it confirms nothing new matches). Extra rounds run only
/// when replacing a match exposes an adjacent match; capping the loop keeps total work O(N).
const MAX_SETTLE_ROUNDS: usize = 8;

/// A span of the original input that is replaced by `[REDACTED:<rule>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Applied {
    start: usize,
    end: usize,
    rule: &'static str,
}

/// Redact secrets from `input`.
///
/// - [`PrivacyMode::Off`] returns `input` untouched with empty findings and `rejected = false`.
/// - [`PrivacyMode::Redact`] replaces every detected secret with `[REDACTED:<rule>]`.
/// - [`PrivacyMode::Strict`] performs the same redaction (so callers never leak secrets even
///   if they log `result.text`) and sets `rejected = !findings.is_empty()`.
/// - Fails closed with [`PrivacyError`] if the Pass 1 PEM scan step budget is exceeded.
///
/// After the initial three-pass scan, if anything was redacted, [`redact`] rescans its own
/// output up to [`MAX_SETTLE_ROUNDS`] times, merging any newly exposed matches back into
/// original byte offsets until a scan finds nothing more. Whenever the output settles within
/// [`MAX_SETTLE_ROUNDS`] rounds, redaction is idempotent:
/// `redact(redact(x).text).text == redact(x).text` with empty second-pass findings.
/// Only a contrived input that chains more than [`MAX_SETTLE_ROUNDS`] cascading newly exposed
/// matches can stop at the round cap before reaching a fixed point.
/// Findings are sorted, non-overlapping UTF-8 byte spans of the original `input`.
pub fn redact(input: &str, mode: PrivacyMode) -> Result<RedactResult, PrivacyError> {
    if mode == PrivacyMode::Off {
        return Ok(RedactResult {
            text: input.to_string(),
            findings: Vec::new(),
            rejected: false,
        });
    }

    let mut spans = scan_once(input)?;
    if spans.is_empty() {
        return Ok(RedactResult {
            text: input.to_string(),
            findings: Vec::new(),
            rejected: false,
        });
    }

    let mut text = apply_spans(input, &spans);
    for _ in 0..MAX_SETTLE_ROUNDS {
        let again = scan_once(&text)?;
        if again.is_empty() {
            break;
        }
        let merged = merge_spans(&spans, map_to_original(&spans, &again));
        if merged == spans {
            break;
        }
        spans = merged;
        text = apply_spans(input, &spans);
    }

    let findings: Vec<RedactFinding> = spans
        .iter()
        .map(|s| RedactFinding {
            rule: s.rule.to_string(),
            start: s.start,
            end: s.end,
        })
        .collect();
    let rejected = mode == PrivacyMode::Strict && !findings.is_empty();
    Ok(RedactResult {
        text,
        findings,
        rejected,
    })
}

/// One run of the three passes over `input`: sorted, non-overlapping spans in `input`'s
/// own byte offsets, each on UTF-8 character boundaries.
fn scan_once(input: &str) -> Result<Vec<Applied>, PrivacyError> {
    let view = CleanView::build(input);
    let clean = view.as_str();
    tick(input.len());
    let pem_budget = input
        .len()
        .saturating_mul(16)
        .saturating_add(4 * 1024 * 1024);

    // Pass 1: step-bounded PEM private key scanner.
    let mut spans = scan_pem_with_budget(clean, pem_budget)?;

    // Pass 2: 25 whole-secret token rules, skipping Pass 1 spans.
    let p2 = scan_whole_secrets(clean, &spans);
    spans.extend(p2);
    spans.sort_by_key(|s| (s.start, s.end));

    // Pass 3: context-aware assignment scanner with entropy and anti-bypass guards.
    let p3 = scan_context_assignments(clean, &spans);
    spans.extend(p3);
    spans.sort_by_key(|s| (s.start, s.end));

    // Defensive dedup / non-overlap guarantee (Pass 1 > Pass 2 > Pass 3 already ensured).
    let mut out: Vec<Applied> = Vec::with_capacity(spans.len());
    for span in spans {
        if span.start >= span.end {
            continue;
        }
        let (orig_start, orig_end) = view.map_span(span.start, span.end);
        if orig_end > input.len() || orig_start >= orig_end {
            continue;
        }
        if let Some(prev) = out.last() {
            if orig_start < prev.end {
                continue;
            }
        }
        out.push(Applied {
            start: orig_start,
            end: orig_end,
            rule: span.rule,
        });
    }
    Ok(out)
}

/// `input` with every span replaced by its `[REDACTED:<rule>]` marker.
fn apply_spans(input: &str, spans: &[Applied]) -> String {
    tick(input.len());
    let mut out = String::with_capacity(input.len() + spans.len() * 24);
    let mut cursor = 0usize;
    for span in spans {
        out.push_str(&input[cursor..span.start]);
        out.push_str("[REDACTED:");
        out.push_str(span.rule);
        out.push(']');
        cursor = span.end;
    }
    out.push_str(&input[cursor..]);
    out
}

/// Translate spans found in `apply_spans(input, base)` back to offsets of `input`.
///
/// A found span that touches a marker takes in the whole original span behind that marker,
/// so a later match never leaves half of an earlier one in the text. Both lists are sorted
/// and free of overlaps, so one forward walk maps them all.
fn map_to_original(base: &[Applied], found: &[Applied]) -> Vec<Applied> {
    tick(base.len() + found.len());
    let mut pieces: Vec<(usize, usize, usize, usize, bool)> =
        Vec::with_capacity(base.len() * 2 + 1);
    let mut out_pos = 0usize;
    let mut orig_pos = 0usize;
    for b in base {
        if b.start > orig_pos {
            let len = b.start - orig_pos;
            pieces.push((out_pos, out_pos + len, orig_pos, b.start, false));
            out_pos += len;
        }
        let marker_len = "[REDACTED:".len() + b.rule.len() + 1;
        pieces.push((out_pos, out_pos + marker_len, b.start, b.end, true));
        out_pos += marker_len;
        orig_pos = b.end;
    }
    pieces.push((out_pos, usize::MAX, orig_pos, usize::MAX, false));

    let mut mapped = Vec::with_capacity(found.len());
    let mut pi = 0usize;
    for f in found {
        if f.start >= f.end {
            continue;
        }
        while pieces[pi].1 <= f.start {
            pi += 1;
        }
        let (p_out, _, p_orig, _, p_marker) = pieces[pi];
        let orig_start = if p_marker {
            p_orig
        } else {
            p_orig + (f.start - p_out)
        };
        while pieces[pi].1 < f.end {
            pi += 1;
        }
        let (e_out, _, e_orig, e_orig_end, e_marker) = pieces[pi];
        let orig_end = if e_marker {
            e_orig_end
        } else {
            e_orig + (f.end - e_out)
        };
        mapped.push(Applied {
            start: orig_start,
            end: orig_end,
            rule: f.rule,
        });
    }
    mapped
}

/// Union of the spans already applied and the newly found ones (both sorted, in original
/// offsets). A new span replaces every earlier span it overlaps and keeps its own rule name.
fn merge_spans(base: &[Applied], found: Vec<Applied>) -> Vec<Applied> {
    fn push_flat(out: &mut Vec<Applied>, s: Applied) {
        match out.last_mut() {
            Some(prev) if s.start < prev.end => prev.end = prev.end.max(s.end),
            _ => out.push(s),
        }
    }
    tick(base.len() + found.len());
    let mut out: Vec<Applied> = Vec::with_capacity(base.len() + found.len());
    let mut bi = 0usize;
    for mut n in found {
        if n.start >= n.end {
            continue;
        }
        while bi < base.len() && base[bi].end <= n.start {
            push_flat(&mut out, base[bi].clone());
            bi += 1;
        }
        while bi < base.len() && base[bi].start < n.end {
            n.start = n.start.min(base[bi].start);
            n.end = n.end.max(base[bi].end);
            bi += 1;
        }
        push_flat(&mut out, n);
    }
    while bi < base.len() {
        push_flat(&mut out, base[bi].clone());
        bi += 1;
    }
    out
}

// Work counter for unit tests that bound scanning complexity by work done rather than
// wall-clock time (compiled out of non-test builds).
#[cfg(test)]
#[allow(clippy::missing_const_for_thread_local)]
mod work_counter {
    thread_local! {
        static WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    #[inline(always)]
    pub(super) fn add(n: usize) {
        WORK.with(|w| w.set(w.get() + n as u64));
    }

    pub(super) fn reset() {
        WORK.with(|w| w.set(0));
    }

    pub(super) fn read() -> u64 {
        WORK.with(|w| w.get())
    }
}

/// Count `n` units of scanning work. Does nothing outside tests.
#[inline(always)]
pub(super) fn tick(_n: usize) {
    #[cfg(test)]
    work_counter::add(_n);
}

#[cfg(test)]
fn reset_work() {
    work_counter::reset();
}

#[cfg(test)]
fn read_work() -> u64 {
    work_counter::read()
}

/// Sanitize a user/display label: strips ASCII control characters and invisible Unicode
/// characters, replaces newlines/tabs with a single space, trims, and caps at 256 chars.
pub fn sanitize_label(input: &str) -> String {
    let mut buf = String::with_capacity(input.len().min(256));
    let mut last_was_ws_replacement = false;

    for ch in input.chars() {
        if ch == '\n' || ch == '\r' || ch == '\t' {
            if !last_was_ws_replacement {
                buf.push(' ');
                last_was_ws_replacement = true;
            }
            continue;
        }
        last_was_ws_replacement = false;
        if ch.is_ascii_control() || ch.is_control() || is_invisible(ch) {
            continue;
        }
        buf.push(ch);
    }

    let trimmed = buf.trim();
    if trimmed.chars().count() <= 256 {
        trimmed.to_string()
    } else {
        trimmed.chars().take(256).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_label_strips_controls_invisibles_and_caps_256() {
        let raw = "  hello\r\n\tworld\x00\x1b\u{200B}\u{FEFF}!  ";
        assert_eq!(sanitize_label(raw), "hello world!");

        let long = "é".repeat(300);
        let capped = sanitize_label(&long);
        assert_eq!(capped.chars().count(), 256);
    }

    #[test]
    fn mode_off_leaves_secrets_untouched() {
        let input = ["aws=AK", "IAIOSFODNN7EXAMPLE"].concat();
        let res = redact(&input, PrivacyMode::Off).unwrap();
        assert_eq!(res.text, input);
        assert!(res.findings.is_empty());
        assert!(!res.rejected);
    }

    #[test]
    fn idempotent_redaction() {
        let input = [
            "password = \"Tr0ub4dor&3!\" token = \"gh",
            "p_1234567890abcdefghij1234567890abcdef\"",
        ]
        .concat();
        let first = redact(&input, PrivacyMode::Redact).unwrap();
        assert_eq!(first.findings.len(), 2);
        let second = redact(&first.text, PrivacyMode::Redact).unwrap();
        assert_eq!(second.text, first.text);
        assert!(second.findings.is_empty());
    }

    #[test]
    fn linear_work_ratio_4n_over_n_for_pathological_inputs() {
        let make_size = |chunk: &str, target: usize| -> String {
            let count = (target / chunk.len()).max(1) + 1;
            chunk.repeat(count)
        };

        let patterns: &[(&str, &str)] = &[
            (
                "pem_unclosed_markers",
                concat!("-----BEGIN RSA ", "PRIVATE KEY-----\n"),
            ),
            ("pem_header_near_miss", "-----BEGIN AAAAAAAAAAAAAAAAAAAA"),
            ("jwt_near_miss", "eyJaaaaaaaaaaa.eyJaaaaaaaaaaa.a "),
            ("azure_accountkey_repeats", "AccountKey="),
            ("sendgrid_near_miss", "SG.SG.SG.SG."),
            (
                "url_scheme_repeats",
                "https://https://postgres://user:pass ",
            ),
            ("openai_sk_repeats", "sk-sk-sk-proj-sk-ant-"),
            (
                "pass3_unclosed_quotes_multiline",
                "password = \"unclosed_value\n",
            ),
            (
                "pass3_unclosed_quotes_singleline",
                "password = \"unclosed_value ",
            ),
            (
                "pass3_unclosed_escaped_quotes",
                "password = \\\"unclosed_value ",
            ),
            (
                "pass3_nested_curly_quotes",
                "password = \u{201C}word one two three ",
            ),
            ("pass3_chained_curly_unclosed", "secret: foo=\u{201C}x "),
            (
                "pass3_chained_curly_closed",
                "secret: foo=\u{201C}placeholder ",
            ),
            ("pass3_chained_single_curly", "secret: foo=\u{2018}x "),
            ("pass3_pwd_eq_chain", "pwd=aaaaaaa="),
            ("pass3_pwd_colon_chain", "pwd:aaaaaaa:"),
            ("pass3_key_assignments", "api_key = xxxxxxxxxx; "),
            (
                "pass3_chained_secret_keys",
                "secret: AWS_SECRET_ACCESS_KEY=placeholder ",
            ),
            ("telegram_digits", "1234567890"),
            (
                "bearer_adjacent_pem",
                concat!("Authorization:Bearer a-----BEGIN ", "PRIVATE KEY----- "),
            ),
        ];

        let small_bytes = 8 * 1024;
        let large_bytes = 32 * 1024;

        for &(name, chunk) in patterns {
            let mut p_small = make_size(chunk, small_bytes);
            let mut p_large = make_size(chunk, large_bytes);
            if matches!(
                name,
                "pass3_nested_curly_quotes" | "pass3_chained_curly_closed"
            ) {
                p_small.push('\u{201D}');
                p_large.push('\u{201D}');
            }

            reset_work();
            let r1 = redact(&p_small, PrivacyMode::Redact)
                .unwrap_or_else(|e| panic!("case {name} small failed: {e}"));
            let w_small = read_work();

            reset_work();
            let r4 = redact(&p_large, PrivacyMode::Redact)
                .unwrap_or_else(|e| panic!("case {name} large failed: {e}"));
            let w_large = read_work();

            assert!(!r1.text.is_empty() && !r4.text.is_empty());
            assert!(w_small > 0, "case {name}: work counter recorded zero");
            // Linear scaling at 4x input size gives ~4x work; quadratic would be ~16x.
            assert!(
                w_large <= w_small.saturating_mul(6),
                "non-linear work growth in {name}: w({}B)={w_small}, w({}B)={w_large} (ratio {:.2}x > 6x)",
                p_small.len(),
                p_large.len(),
                (w_large as f64) / (w_small as f64)
            );
            assert!(
                w_large <= (p_large.len() as u64).saturating_mul(40),
                "excessive per-byte work in {name}: w={w_large} for {} bytes",
                p_large.len()
            );
        }
    }
}
