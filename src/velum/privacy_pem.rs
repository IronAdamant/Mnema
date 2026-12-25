//! Pass 1 of the privacy scanner: linear-time, step-bounded PEM private key block scanner.

use super::privacy::{tick, PrivacyError, Span};

const PEM_BEGIN_PREFIX: &[u8] = b"-----BEGIN ";
const PEM_END_PREFIX: &[u8] = b"-----END ";
const PEM_DASHES: &[u8] = b"-----";
const MAX_PEM_LABEL_LEN: usize = 64;

pub(super) fn scan_pem_with_budget(input: &str, budget: usize) -> Result<Vec<Span>, PrivacyError> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut spans = Vec::new();
    let mut i = 0usize;
    let mut steps = 0usize;

    while i < len {
        // Fast-forward to the next `-` byte while keeping exact byte-step budget accounting.
        let rel = match bytes[i..].iter().position(|&b| b == b'-') {
            Some(r) => r,
            None => {
                steps = steps.saturating_add(len - i);
                if steps > budget {
                    return Err(PrivacyError::new(
                        "PEM private key scanner exceeded step budget",
                    ));
                }
                break;
            }
        };
        steps = steps.saturating_add(rel + 1);
        if steps > budget {
            return Err(PrivacyError::new(
                "PEM private key scanner exceeded step budget",
            ));
        }
        i += rel;

        if starts_with_ascii_ci(&bytes[i..], PEM_BEGIN_PREFIX) {
            if let Some((label, header_end)) = parse_pem_private_key_header(bytes, i) {
                steps = steps.saturating_add(header_end - i);
                if steps > budget {
                    return Err(PrivacyError::new(
                        "PEM private key scanner exceeded step budget",
                    ));
                }
                // Linearly scan forward for matching `-----END <label>-----` without backtracking.
                let mut j = header_end;
                let mut body_end = header_end;
                let mut in_contiguous_body = true;
                let mut matched_end: Option<usize> = None;
                let mut next_begin: Option<usize> = None;

                while j < len {
                    steps = steps.saturating_add(1);
                    if steps > budget {
                        return Err(PrivacyError::new(
                            "PEM private key scanner exceeded step budget",
                        ));
                    }

                    if bytes[j] == b'-' {
                        if let Some(end_after) = match_pem_end_marker(bytes, j, label) {
                            steps = steps.saturating_add(end_after - j);
                            if steps > budget {
                                return Err(PrivacyError::new(
                                    "PEM private key scanner exceeded step budget",
                                ));
                            }
                            matched_end = Some(end_after);
                            break;
                        }
                        if starts_with_ascii_ci(&bytes[j..], PEM_BEGIN_PREFIX)
                            && parse_pem_private_key_header(bytes, j).is_some()
                        {
                            next_begin = Some(j);
                            break;
                        }
                    }

                    if in_contiguous_body {
                        // Lazily inspect a single PEM body line without scanning past the
                        // first non-body byte so repeated single-line headers stay O(N).
                        let (line_kind, consumed) = scan_pem_body_line(bytes, j, j > header_end);
                        steps = steps.saturating_add(consumed);
                        if steps > budget {
                            return Err(PrivacyError::new(
                                "PEM private key scanner exceeded step budget",
                            ));
                        }
                        match line_kind {
                            PemBodyLine::Continue(line_end) => {
                                let trimmed_end = trim_trailing_crlf(bytes, line_end);
                                if trimmed_end > body_end {
                                    body_end = trimmed_end;
                                }
                                j = line_end;
                                continue;
                            }
                            PemBodyLine::Terminal(end_pos) => {
                                if end_pos > body_end {
                                    body_end = end_pos;
                                }
                                in_contiguous_body = false;
                                j = end_pos;
                                continue;
                            }
                            PemBodyLine::NotBody => {
                                in_contiguous_body = false;
                            }
                        }
                    }

                    j += 1;
                }

                if let Some(end_pos) = matched_end {
                    spans.push(Span {
                        start: i,
                        end: end_pos,
                        rule: "pem_private_key",
                    });
                    i = end_pos;
                    continue;
                } else if let Some(nb) = next_begin {
                    // Unclosed PEM private key followed by another BEGIN: fail closed by redacting
                    // the unclosed block and immediately continuing at the next BEGIN.
                    spans.push(Span {
                        start: i,
                        end: body_end.max(header_end),
                        rule: "pem_private_key",
                    });
                    i = nb;
                    continue;
                } else {
                    // Unclosed PEM private key reaching EOF: redact header + contiguous key body.
                    spans.push(Span {
                        start: i,
                        end: body_end.max(header_end),
                        rule: "pem_private_key",
                    });
                    break;
                }
            }
        }

        i += 1;
    }

    tick(steps);
    Ok(spans)
}

/// Parse `-----BEGIN [A-Za-z0-9 -]*PRIVATE KEY[A-Za-z0-9 -]*-----` (ASCII case-insensitive) at `pos`.
/// Returns `(label_slice, end_offset_after_closing_dashes)`.
fn parse_pem_private_key_header(bytes: &[u8], pos: usize) -> Option<(&[u8], usize)> {
    let label_start = pos + PEM_BEGIN_PREFIX.len();
    let max_end = bytes.len().min(label_start + MAX_PEM_LABEL_LEN);
    let mut k = label_start;
    while k < max_end {
        let b = bytes[k];
        if b == b'-' {
            if bytes[k..].starts_with(PEM_DASHES) {
                let label = &bytes[label_start..k];
                if contains_subslice_ascii_ci(label, b"PRIVATE KEY") {
                    return Some((label, k + PEM_DASHES.len()));
                }
                return None;
            }
            // Allow single internal hyphens inside RFC 7468 labels like `RSA-PSS PRIVATE KEY`.
            if k > label_start
                && k + 1 < max_end
                && bytes[k - 1].is_ascii_alphanumeric()
                && bytes[k + 1].is_ascii_alphanumeric()
            {
                k += 1;
                continue;
            }
            return None;
        }
        if !(b.is_ascii_alphanumeric() || b == b' ') {
            return None;
        }
        k += 1;
    }
    None
}

fn match_pem_end_marker(bytes: &[u8], pos: usize, label: &[u8]) -> Option<usize> {
    if !starts_with_ascii_ci(&bytes[pos..], PEM_END_PREFIX) {
        return None;
    }
    let after_prefix = pos + PEM_END_PREFIX.len();
    let after_label = after_prefix + label.len();
    if after_label + PEM_DASHES.len() > bytes.len() {
        return None;
    }
    if bytes[after_prefix..after_label].eq_ignore_ascii_case(label)
        && &bytes[after_label..after_label + PEM_DASHES.len()] == PEM_DASHES
    {
        Some(after_label + PEM_DASHES.len())
    } else {
        None
    }
}

fn trim_trailing_crlf(bytes: &[u8], mut end: usize) -> usize {
    while end > 0 && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
        end -= 1;
    }
    end
}

enum PemBodyLine {
    /// Complete PEM line ending at `\n` or EOF; keep scanning contiguous body lines.
    Continue(usize),
    /// Contiguous base64 body ending at a structural delimiter (e.g. closing JSON `"` or `-----END`).
    Terminal(usize),
    /// Not a PEM body fragment.
    NotBody,
}

fn starts_with_escaped_quote(rest: &[u8]) -> bool {
    let mut p = 0usize;
    while p < rest.len() && rest[p] == b'\\' {
        p += 1;
    }
    p > 0 && p < rest.len() && matches!(rest[p], b'"' | b'\'')
}

fn is_pem_terminal_delim(bytes: &[u8], pos: usize) -> bool {
    let rest = &bytes[pos..];
    if rest.is_empty() {
        return true;
    }
    matches!(
        rest[0],
        b'"' | b'\'' | b'`' | b'}' | b']' | b')' | b',' | b';' | b'<'
    ) || starts_with_escaped_quote(rest)
        || starts_with_ascii_ci(rest, PEM_END_PREFIX)
        || starts_with_ascii_ci(rest, PEM_BEGIN_PREFIX)
}

const ARMOR_HEADERS: &[&[u8]] = &[
    b"Proc-Type:",
    b"DEK-Info:",
    b"Version:",
    b"Comment:",
    b"Charset:",
    b"Hash:",
];

fn matches_armor_header(rest: &[u8]) -> bool {
    ARMOR_HEADERS
        .iter()
        .any(|hdr| starts_with_ascii_ci(rest, hdr))
}

fn parse_u16_hex(bytes: &[u8], pos: usize) -> Option<u16> {
    if pos + 4 > bytes.len() {
        return None;
    }
    let mut val = 0u16;
    for &b in &bytes[pos..pos + 4] {
        let d = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        val = (val << 4) | u16::from(d);
    }
    Some(val)
}

/// Match JSON-escaped PEM line breaks/whitespace/slash with arbitrary backslash runs:
/// returns `Some((consumed_len, is_newline, is_b64_slash))`.
fn escaped_pem_seq(bytes: &[u8], pos: usize) -> Option<(usize, bool, bool)> {
    if pos >= bytes.len() || bytes[pos] != b'\\' {
        return None;
    }
    let mut p = pos;
    while p < bytes.len() && bytes[p] == b'\\' {
        p += 1;
    }
    if p >= bytes.len() {
        return None;
    }
    match bytes[p] {
        b'n' | b'r' => Some((p + 1 - pos, true, false)),
        b't' => Some((p + 1 - pos, false, false)),
        b'/' => Some((p + 1 - pos, false, true)),
        b'u' => {
            let code = parse_u16_hex(bytes, p + 1)?;
            match code {
                0x000a | 0x000d => Some((p + 5 - pos, true, false)),
                0x0009 | 0x0020 => Some((p + 5 - pos, false, false)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Inspect one line starting at `start` to see if it is a valid PEM body fragment
/// (blank line, PEM/PGP armor header, or base64 / JSON-escaped content).
/// Stops at the first non-body byte so single-line inputs with many headers stay linear.
fn scan_pem_body_line(bytes: &[u8], start: usize, after_newline: bool) -> (PemBodyLine, usize) {
    let len = bytes.len();
    let mut k = start;
    while k < len && (bytes[k] == b' ' || bytes[k] == b'\t') {
        k += 1;
    }
    let had_leading_space = k > start;
    if k >= len {
        return (PemBodyLine::Continue(len), k - start);
    }
    if bytes[k] == b'\r' {
        k += 1;
        if k < len && bytes[k] == b'\n' {
            k += 1;
        }
        return (PemBodyLine::Continue(k), k - start);
    }
    if bytes[k] == b'\n' {
        k += 1;
        return (PemBodyLine::Continue(k), k - start);
    }

    // Raw multi-line PEM / PGP armor headers (`Proc-Type: 4,ENCRYPTED`, `DEK-Info: ...`).
    if matches_armor_header(&bytes[k..]) {
        while k < len && bytes[k] != b'\n' {
            if bytes[k] == b'-'
                && (starts_with_ascii_ci(&bytes[k..], PEM_BEGIN_PREFIX)
                    || starts_with_ascii_ci(&bytes[k..], PEM_END_PREFIX))
            {
                return (PemBodyLine::NotBody, k - start);
            }
            k += 1;
        }
        if k < len && bytes[k] == b'\n' {
            k += 1;
        }
        return (PemBodyLine::Continue(k), k - start);
    }

    // Base64 body and single-line JSON-escaped PEM content (`\n`, `\r`, `\t`, `\u000a`,
    // `\u000d`, `\\\\n`, `\/`, indented lines, and escaped `Proc-Type:`/`DEK-Info:` headers).
    let mut has_b64 = false;
    let mut saw_escaped_nl = false;
    let mut at_line_start = true;
    let mut last_content_end = k;
    while k < len {
        let b = bytes[k];
        if b == b'\\' {
            if let Some((esc_len, is_nl, is_slash)) = escaped_pem_seq(bytes, k) {
                if is_nl {
                    saw_escaped_nl = true;
                    at_line_start = true;
                } else if is_slash {
                    has_b64 = true;
                    at_line_start = false;
                    last_content_end = k + esc_len;
                } else if !saw_escaped_nl && !at_line_start {
                    break;
                }
                k += esc_len;
                continue;
            }
            break;
        }
        if (b == b' ' || b == b'\t') && saw_escaped_nl && at_line_start {
            k += 1;
            continue;
        }
        if saw_escaped_nl && at_line_start && matches_armor_header(&bytes[k..]) {
            while k < len && !matches!(bytes[k], b'\n' | b'\r' | b'"' | b'\'' | b'`') {
                if bytes[k] == b'\\' {
                    if let Some((_, true, _)) = escaped_pem_seq(bytes, k) {
                        break;
                    }
                    if starts_with_escaped_quote(&bytes[k..]) {
                        break;
                    }
                }
                if bytes[k] == b'-'
                    && (starts_with_ascii_ci(&bytes[k..], PEM_BEGIN_PREFIX)
                        || starts_with_ascii_ci(&bytes[k..], PEM_END_PREFIX))
                {
                    break;
                }
                k += 1;
            }
            last_content_end = k;
            at_line_start = false;
            continue;
        }
        if b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=' {
            has_b64 = true;
            at_line_start = false;
            k += 1;
            last_content_end = k;
            continue;
        }
        break;
    }
    let body_end = if saw_escaped_nl { last_content_end } else { k };
    while k < len && (bytes[k] == b' ' || bytes[k] == b'\t' || bytes[k] == b'\r') {
        k += 1;
    }
    if k < len {
        if bytes[k] == b'\n' {
            k += 1;
            let res = if has_b64 {
                PemBodyLine::Continue(k)
            } else {
                PemBodyLine::NotBody
            };
            return (res, k - start);
        }
        if has_b64
            && (saw_escaped_nl
                || ((after_newline || !had_leading_space) && is_pem_terminal_delim(bytes, k)))
        {
            return (PemBodyLine::Terminal(body_end), (k - start).max(1));
        }
        return (PemBodyLine::NotBody, (k - start).max(1));
    }
    let res = if has_b64 {
        PemBodyLine::Continue(len)
    } else {
        PemBodyLine::NotBody
    };
    (res, k - start)
}

fn starts_with_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len() && haystack[..needle.len()].eq_ignore_ascii_case(needle)
}

fn contains_subslice_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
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
    use super::*;

    #[test]
    fn pem_budget_exceeded_fails_closed() {
        let input = [
            "-----BEGIN RSA ",
            "PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA ",
            "PRIVATE KEY-----",
        ]
        .concat();
        let err = scan_pem_with_budget(&input, 5).expect_err("tiny budget must fail closed");
        assert!(err.to_string().contains("budget"));
    }
}
