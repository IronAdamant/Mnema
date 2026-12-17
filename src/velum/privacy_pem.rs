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

        if bytes[i..].starts_with(PEM_BEGIN_PREFIX) {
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
                        if bytes[j..].starts_with(PEM_BEGIN_PREFIX)
                            && parse_pem_private_key_header(bytes, j).is_some()
                        {
                            next_begin = Some(j);
                            break;
                        }
                    }

                    if in_contiguous_body {
                        // Lazily inspect a single PEM body line without scanning past the
                        // first non-body byte so repeated single-line headers stay O(N).
                        let (line_ok, consumed) = scan_pem_body_line(bytes, j);
                        steps = steps.saturating_add(consumed);
                        if steps > budget {
                            return Err(PrivacyError::new(
                                "PEM private key scanner exceeded step budget",
                            ));
                        }
                        if let Some(line_end) = line_ok {
                            let trimmed_end = trim_trailing_crlf(bytes, line_end);
                            if trimmed_end > body_end {
                                body_end = trimmed_end;
                            }
                            j = line_end;
                            continue;
                        } else {
                            in_contiguous_body = false;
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

/// Parse `-----BEGIN [A-Z0-9 ]*PRIVATE KEY[A-Z0-9 ]*-----` at `pos`.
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
                if contains_subslice(label, b"PRIVATE KEY") {
                    return Some((label, k + PEM_DASHES.len()));
                }
            }
            return None;
        }
        if !(b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ') {
            return None;
        }
        k += 1;
    }
    None
}

fn match_pem_end_marker(bytes: &[u8], pos: usize, label: &[u8]) -> Option<usize> {
    if !bytes[pos..].starts_with(PEM_END_PREFIX) {
        return None;
    }
    let after_prefix = pos + PEM_END_PREFIX.len();
    let after_label = after_prefix + label.len();
    if after_label + PEM_DASHES.len() > bytes.len() {
        return None;
    }
    if &bytes[after_prefix..after_label] == label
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

/// Inspect one line starting at `start` to see if it is a valid PEM body fragment
/// (blank line, PEM/PGP armor header, or base64 / escaped `\n` / `\r` content).
/// Stops at the first non-body byte so single-line inputs with many headers stay linear.
/// Returns `(Some(line_end_after_lf_or_eof), bytes_inspected)` on match, or
/// `(None, bytes_inspected)` on mismatch.
fn scan_pem_body_line(bytes: &[u8], start: usize) -> (Option<usize>, usize) {
    let len = bytes.len();
    let mut k = start;
    while k < len && (bytes[k] == b' ' || bytes[k] == b'\t') {
        k += 1;
    }
    if k >= len {
        return (Some(len), k - start);
    }
    if bytes[k] == b'\r' {
        k += 1;
        if k < len && bytes[k] == b'\n' {
            k += 1;
        }
        return (Some(k), k - start);
    }
    if bytes[k] == b'\n' {
        k += 1;
        return (Some(k), k - start);
    }

    // PEM / PGP armor headers like `Proc-Type: 4,ENCRYPTED`, `DEK-Info: ...`, `Version: ...`
    let rest = &bytes[k..];
    if rest.starts_with(b"Proc-Type:")
        || rest.starts_with(b"DEK-Info:")
        || rest.starts_with(b"Version:")
        || rest.starts_with(b"Comment:")
        || rest.starts_with(b"Charset:")
        || rest.starts_with(b"Hash:")
    {
        while k < len && bytes[k] != b'\n' {
            if bytes[k] == b'-'
                && (bytes[k..].starts_with(PEM_BEGIN_PREFIX)
                    || bytes[k..].starts_with(PEM_END_PREFIX))
            {
                return (None, k - start);
            }
            k += 1;
        }
        if k < len && bytes[k] == b'\n' {
            k += 1;
        }
        return (Some(k), k - start);
    }

    // Allow base64 characters and escaped `\n` / `\r` inside single-line JSON strings,
    // stopping immediately at quotes, dashes, or unrelated prose.
    let mut has_b64 = false;
    while k < len {
        let b = bytes[k];
        if b == b'\\' && k + 1 < len && (bytes[k + 1] == b'n' || bytes[k + 1] == b'r') {
            k += 2;
            continue;
        }
        if b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=' {
            has_b64 = true;
            k += 1;
            continue;
        }
        break;
    }
    while k < len && (bytes[k] == b' ' || bytes[k] == b'\t' || bytes[k] == b'\r') {
        k += 1;
    }
    if k < len {
        if bytes[k] == b'\n' {
            k += 1;
            return (if has_b64 { Some(k) } else { None }, k - start);
        }
        return (None, (k - start).max(1));
    }
    (if has_b64 { Some(len) } else { None }, k - start)
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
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
