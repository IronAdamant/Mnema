//! Shared boundary, escape-sequence, sentinel, and entropy helpers for the privacy scanner.

use super::privacy::{tick, KNOWN_RULES};
use super::unicode::shannon_entropy;

/// Most backslashes read in front of one quote (`\\\\\\\"` is a quote escaped three times).
pub(super) const MAX_QUOTE_BACKSLASHES: usize = 7;

/// Fast zero-allocation Shannon entropy for ASCII strings, falling back to
/// `super::unicode::shannon_entropy` for non-ASCII inputs.
pub(super) fn fast_shannon_entropy(s: &str) -> f64 {
    if !s.is_ascii() {
        return shannon_entropy(s);
    }
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 128];
    let mut seen = [0u8; 128];
    let mut seen_len = 0usize;
    for &b in bytes {
        let idx = b as usize;
        if counts[idx] == 0 {
            seen[seen_len] = b;
            seen_len += 1;
        }
        counts[idx] += 1;
    }
    let total = bytes.len() as f64;
    let mut entropy = 0.0_f64;
    for &b in &seen[..seen_len] {
        let p = (counts[b as usize] as f64) / total;
        entropy -= p * p.log2();
    }
    if entropy <= 0.0 {
        0.0
    } else {
        entropy
    }
}

pub(super) fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Length in bytes of a backslash or percent escape that ends exactly at `pos`, or 0.
///
/// Recognised: `\n` and the other one-letter escapes (`a b e f n r t v`), octal `\0` to
/// `\377`, `\xHH`, `\uHHHH`, `\UHHHHHHHH`, and URL `%HH`. Text that arrives inside a JSON
/// string, a log line or a URL carries its line breaks and separators in this form, and the
/// last letter or digit of the escape is not part of the word that follows it.
pub(super) fn escape_len_before(bytes: &[u8], pos: usize) -> usize {
    let hex = |from: usize, to: usize| bytes[from..to].iter().all(u8::is_ascii_hexdigit);
    if pos >= 3 && bytes[pos - 3] == b'%' && hex(pos - 2, pos) {
        return 3;
    }
    if pos >= 2
        && bytes[pos - 2] == b'\\'
        && matches!(
            bytes[pos - 1],
            b'a' | b'b' | b'e' | b'f' | b'n' | b'r' | b't' | b'v'
        )
    {
        return 2;
    }
    for digits in 1..=3usize {
        if pos > digits
            && bytes[pos - digits - 1] == b'\\'
            && bytes[pos - digits..pos]
                .iter()
                .all(|b| (b'0'..=b'7').contains(b))
        {
            return digits + 1;
        }
    }
    if pos >= 4
        && bytes[pos - 4] == b'\\'
        && (bytes[pos - 3] == b'x' || bytes[pos - 3] == b'X')
        && hex(pos - 2, pos)
    {
        return 4;
    }
    if pos >= 6 && bytes[pos - 6] == b'\\' && bytes[pos - 5] == b'u' && hex(pos - 4, pos) {
        return 6;
    }
    if pos >= 10 && bytes[pos - 10] == b'\\' && bytes[pos - 9] == b'U' && hex(pos - 8, pos) {
        return 10;
    }
    0
}

/// Length in bytes of a backslash or percent escape that starts at `pos`, or 0.
pub(super) fn escape_len_at(bytes: &[u8], pos: usize) -> usize {
    let rem = bytes.len().saturating_sub(pos);
    if rem < 2 {
        return 0;
    }
    if bytes[pos] == b'%'
        && rem >= 3
        && bytes[pos + 1].is_ascii_hexdigit()
        && bytes[pos + 2].is_ascii_hexdigit()
    {
        return 3;
    }
    if bytes[pos] != b'\\' {
        return 0;
    }
    let next = bytes[pos + 1];
    if matches!(next, b'a' | b'b' | b'e' | b'f' | b'n' | b'r' | b't' | b'v') {
        return 2;
    }
    if (next == b'x' || next == b'X')
        && rem >= 4
        && bytes[pos + 2..pos + 4].iter().all(u8::is_ascii_hexdigit)
    {
        return 4;
    }
    if next == b'u' && rem >= 6 && bytes[pos + 2..pos + 6].iter().all(u8::is_ascii_hexdigit) {
        return 6;
    }
    if next == b'U' && rem >= 10 && bytes[pos + 2..pos + 10].iter().all(u8::is_ascii_hexdigit) {
        return 10;
    }
    if (b'0'..=b'7').contains(&next) {
        let mut digits = 1usize;
        while digits < 3 && pos + 1 + digits < bytes.len() {
            if (b'0'..=b'7').contains(&bytes[pos + 1 + digits]) {
                digits += 1;
            } else {
                break;
            }
        }
        return 1 + digits;
    }
    0
}

/// True when the byte before `pos` cannot be the tail of a longer word: the start of the
/// input, a byte for which `joins` is false, the end of an escape sequence, or a
/// `[REDACTED` prefix glued on to hide a token.
pub(super) fn starts_new_word(bytes: &[u8], pos: usize, joins: fn(u8) -> bool) -> bool {
    pos == 0
        || !joins(bytes[pos - 1])
        || escape_len_before(bytes, pos) > 0
        || is_redacted_glued_before(bytes, pos)
}

pub(super) fn is_left_boundary(bytes: &[u8], pos: usize) -> bool {
    starts_new_word(bytes, pos, is_ident_byte)
}

pub(super) fn is_left_boundary_no_dash(bytes: &[u8], pos: usize) -> bool {
    starts_new_word(bytes, pos, |b| is_ident_byte(b) || b == b'-')
}

pub(super) fn is_left_boundary_no_dot(bytes: &[u8], pos: usize) -> bool {
    starts_new_word(bytes, pos, |b| is_ident_byte(b) || b == b'.' || b == b'-')
}

/// Left edge for rules that start at a keyword or URL scheme (`https://`,
/// `Authorization`, `AccountKey=`): the previous byte may be anything that does not continue
/// a word, or the end of an escape sequence.
pub(super) fn follows_word_byte(bytes: &[u8], pos: usize, joins: fn(u8) -> bool) -> bool {
    pos > 0 && joins(bytes[pos - 1]) && escape_len_before(bytes, pos) == 0
}

/// Length of an exact marker this module writes (`[REDACTED]` or `[REDACTED:<known rule>]`)
/// that starts at `pos`, if there is one.
pub(super) fn exact_sentinel_len_at(bytes: &[u8], pos: usize, limit: usize) -> Option<usize> {
    let rest = &bytes[pos..limit];
    if !rest.starts_with(b"[REDACTED") {
        return None;
    }
    if rest.len() >= 10 && rest[9] == b']' {
        return Some(10);
    }
    if rest.len() < 11 || rest[9] != b':' {
        return None;
    }
    // The longest rule name is well under 32 bytes.
    let close = rest[10..rest.len().min(10 + 32)]
        .iter()
        .position(|&b| b == b']')?;
    let rule = std::str::from_utf8(&rest[10..10 + close]).ok()?;
    if KNOWN_RULES.contains(&rule) {
        Some(10 + close + 1)
    } else {
        None
    }
}

/// Skip an optional quote at `pos`, with any backslashes that escape it (`"`, `'`, `\"`,
/// `\\\"`). Returns the position after it, or `pos` when there is no quote.
pub(super) fn skip_optional_quote(bytes: &[u8], pos: usize, limit: usize) -> usize {
    let mut k = pos;
    while k < limit && bytes[k] == b'\\' && k - pos < MAX_QUOTE_BACKSLASHES {
        k += 1;
    }
    if k < limit && (bytes[k] == b'"' || bytes[k] == b'\'') {
        k + 1
    } else {
        pos
    }
}

fn is_redacted_glued_before(bytes: &[u8], pos: usize) -> bool {
    if pos >= 9 && bytes[pos - 9..pos].eq_ignore_ascii_case(b"[REDACTED") {
        return true;
    }
    if pos >= 10
        && (bytes[pos - 1] == b'_' || bytes[pos - 1] == b':' || bytes[pos - 1] == b'-')
        && bytes[pos - 10..pos - 1].eq_ignore_ascii_case(b"[REDACTED")
    {
        return true;
    }
    false
}

pub(super) fn is_right_ident_boundary(bytes: &[u8], end: usize, limit: usize) -> bool {
    end >= limit || !is_ident_byte(bytes[end])
}

pub(super) fn scan_while(bytes: &[u8], start: usize, limit: usize, pred: fn(u8) -> bool) -> usize {
    let mut k = start;
    while k < limit && pred(bytes[k]) {
        k += 1;
    }
    tick(k - start);
    k
}

pub(super) fn is_token_alnum(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

pub(super) fn is_token_alnum_under(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(super) fn is_token_alnum_dash(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-'
}

pub(super) fn is_token_b64url(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

pub(super) fn is_aws_base32(b: u8) -> bool {
    b.is_ascii_uppercase() || (b'2'..=b'7').contains(&b)
}

pub(super) fn is_repeated_char(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    let first = bytes[0];
    bytes.iter().all(|&b| b == first)
}

pub(super) fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

#[cfg(test)]
mod tests {
    use super::super::privacy::{redact, PrivacyMode};

    #[test]
    fn authorization_bearer_adjacent_pem_is_idempotent_without_stray_bracket() {
        let cases = [
            ["Authorization:Bearer a-----BEGIN ", "PRIVATE KEY-----"].concat(),
            [
                "Authorization: Bearer a-----BEGIN ",
                "PRIVATE KEY-----\nMIIE\n-----END ",
                "PRIVATE KEY-----",
            ]
            .concat(),
            ["password=a-----BEGIN ", "PRIVATE KEY-----"].concat(),
            [
                "https://user:a-----BEGIN ",
                "PRIVATE KEY-----@db.example.invalid",
            ]
            .concat(),
        ];
        for input in cases {
            let first = redact(&input, PrivacyMode::Redact).unwrap();
            assert!(!first.findings.is_empty(), "expected match on {input:?}");
            let second = redact(&first.text, PrivacyMode::Redact).unwrap();
            assert_eq!(
                second.text, first.text,
                "second pass altered output for {input:?}\nfirst:  {:?}\nsecond: {:?}",
                first.text, second.text
            );
            assert!(
                second.findings.is_empty(),
                "second pass reported findings on {input:?}: {:?}",
                second.findings
            );
            assert!(
                !first.text.contains("]]"),
                "stray closing bracket in {:?}",
                first.text
            );
        }
    }

    #[test]
    fn json_escapes_and_chained_aws_secret_redacted_in_redact_and_strict() {
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "json_escape_github",
                [
                    "{\"out\":\"a\\ngh",
                    "p_1234567890abcdefghij1234567890abcdef\"}",
                ]
                .concat(),
                "github_token",
            ),
            (
                "json_escape_aws_key",
                ["{\"out\":\"a\\nAK", "IAIOSFODNN7EXAMPLE\"}"].concat(),
                "aws_access_key",
            ),
            (
                "json_escape_anthropic",
                [
                    "{\"out\":\"a\\nsk-ant-",
                    "api03-9988776655abcdefghij123456\"}",
                ]
                .concat(),
                "anthropic_key",
            ),
            (
                "json_escape_slack",
                [
                    "{\"out\":\"a\\nxoxb-",
                    "123456789012-123456789012-AbCdEfGhIjKlMnOpQrStUvWx\"}",
                ]
                .concat(),
                "slack_token",
            ),
            (
                "json_escape_jwt",
                "{\"out\":\"a\\neyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\"}".to_string(),
                "jwt",
            ),
            (
                "json_escape_url_creds",
                "{\"out\":\"a\\nhttps://admin:Sup3rS3cr3tPass!@db.example.invalid/app\"}".to_string(),
                "url_credentials",
            ),
            (
                "json_escaped_password_field",
                "{\"out\":\"{\\\"password\\\":\\\"Tr0ub4dor&3!\\\"}\"}".to_string(),
                "context_password",
            ),
            (
                "json_escape_unquoted_password",
                "{\"out\":\"a\\npassword=Tr0ub4dor&3!\\nmore\"}".to_string(),
                "context_password",
            ),
            (
                "chained_secret_aws_secret_access_key",
                "secret: AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".to_string(),
                "context_key",
            ),
        ];

        for (name, input, expected_rule) in cases {
            for mode in [PrivacyMode::Redact, PrivacyMode::Strict] {
                let res = redact(&input, mode).unwrap();
                assert!(
                    res.findings.iter().any(|f| f.rule == expected_rule),
                    "case {name} ({mode:?}) missed {expected_rule}: findings={:?}, text={:?}",
                    res.findings,
                    res.text
                );
                assert_eq!(
                    res.rejected,
                    mode == PrivacyMode::Strict,
                    "case {name} ({mode:?}) rejected mismatch"
                );
                let second = redact(&res.text, PrivacyMode::Redact).unwrap();
                assert_eq!(second.text, res.text, "case {name} not idempotent");
                assert!(second.findings.is_empty(), "case {name} re-triggered");
            }
        }
    }
}
