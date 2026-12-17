//! Pass 2 Shopify, Linear, Supabase, Authorization Bearer, Telegram, Azure, and Vault matchers.

use super::privacy::{tick, Span};
use super::privacy_placeholders::{
    is_benign_placeholder, is_env_var_ref, is_exact_redacted_sentinel, is_uuid,
    strip_exact_redacted_sentinels, strip_glued_redacted_prefix,
};
use super::privacy_tokens::try_match_specific_token_at;
use super::privacy_tokens_helpers::{
    exact_sentinel_len_at, fast_shannon_entropy, follows_word_byte, is_ident_byte,
    is_left_boundary, is_left_boundary_no_dot, is_repeated_char, is_right_ident_boundary,
    is_token_alnum, is_token_b64url, scan_while, skip_optional_quote,
};

// Rule 18: Shopify tokens (shpat_, shpca_, shppa_, shpss_)
pub(super) fn match_shopify_token(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    if !(s.starts_with(b"shpat_")
        || s.starts_with(b"shpca_")
        || s.starts_with(b"shppa_")
        || s.starts_with(b"shpss_"))
    {
        return None;
    }
    let end = scan_while(bytes, i + 6, limit, is_token_alnum);
    let body = &bytes[i + 6..end];
    if body.len() < 20 || is_repeated_char(body) || !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "shopify_token",
        },
        end,
    ))
}

// Rule 19: Linear API key (lin_api_)
pub(super) fn match_linear_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) || !bytes[i..limit].starts_with(b"lin_api_") {
        return None;
    }
    let end = scan_while(bytes, i + 8, limit, is_token_alnum);
    let body = &bytes[i + 8..end];
    if body.len() < 20 || is_repeated_char(body) || !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "linear_api_key",
        },
        end,
    ))
}

// Rule 20: Supabase secret (sbp_, sb_secret_)
pub(super) fn match_supabase_secret(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    let pfx_len = if s.starts_with(b"sb_secret_") {
        10
    } else if s.starts_with(b"sbp_") {
        4
    } else {
        return None;
    };
    let end = scan_while(bytes, i + pfx_len, limit, is_token_b64url);
    let body = &bytes[i + pfx_len..end];
    if body.len() < 20 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "supabase_secret",
        },
        end,
    ))
}

// Rule 21: Authorization: Bearer <high-entropy >=20>
pub(super) fn match_authorization_bearer(
    bytes: &[u8],
    i: usize,
    limit: usize,
) -> Option<(Span, usize)> {
    if follows_word_byte(bytes, i, is_ident_byte) {
        return None;
    }
    let hdr = b"authorization";
    if i + hdr.len() >= limit || !bytes[i..i + hdr.len()].eq_ignore_ascii_case(hdr) {
        return None;
    }
    // Optional closing quote of the name in JSON (`"Authorization": "Bearer ..."`), plain
    // or escaped (`\"Authorization\": \"Bearer ...\"`).
    let mut k = skip_optional_quote(bytes, i + hdr.len(), limit);
    while k < limit && (bytes[k] == b' ' || bytes[k] == b'\t') {
        k += 1;
    }
    if k >= limit || bytes[k] != b':' {
        return None;
    }
    k += 1;
    while k < limit && (bytes[k] == b' ' || bytes[k] == b'\t') {
        k += 1;
    }
    k = skip_optional_quote(bytes, k, limit);
    let bearer = b"bearer";
    if k + bearer.len() >= limit || !bytes[k..k + bearer.len()].eq_ignore_ascii_case(bearer) {
        return None;
    }
    k += bearer.len();
    if k >= limit || (bytes[k] != b' ' && bytes[k] != b'\t') {
        return None;
    }
    while k < limit && (bytes[k] == b' ' || bytes[k] == b'\t') {
        k += 1;
    }
    let tok_start = k;
    let tok_end = scan_bearer_token(bytes, tok_start, limit);
    if tok_end <= tok_start {
        return None;
    }

    // Prefer a specific Pass 2 rule if the bearer payload itself is a known token (JWT, ghp_, etc.).
    if let Some((spec_span, spec_next)) = try_match_specific_token_at(bytes, tok_start, tok_end) {
        if spec_span.start == tok_start && spec_span.end == tok_end {
            return Some((spec_span, spec_next));
        }
    }

    let raw_tok = std::str::from_utf8(&bytes[tok_start..tok_end]).ok()?;
    if is_exact_redacted_sentinel(raw_tok) {
        return None;
    }
    let glued = strip_glued_redacted_prefix(raw_tok);
    let glued_cleaned = glued.map(strip_exact_redacted_sentinels);
    let core = glued_cleaned
        .as_deref()
        .unwrap_or(raw_tok)
        .trim_matches(|c: char| !c.is_ascii() || c.is_ascii_whitespace());

    if is_benign_placeholder(core) || is_env_var_ref(core) || is_uuid(core) {
        return None;
    }

    if glued.is_some() {
        return if !core.is_empty() {
            Some((
                Span {
                    start: tok_start,
                    end: tok_end,
                    rule: "bearer_token",
                },
                tok_end,
            ))
        } else {
            None
        };
    }

    if core.len() < 20 {
        return None;
    }
    let ent = fast_shannon_entropy(core).max(fast_shannon_entropy(raw_tok));
    if ent < 3.0 {
        return None;
    }
    Some((
        Span {
            start: tok_start,
            end: tok_end,
            rule: "bearer_token",
        },
        tok_end,
    ))
}

fn scan_bearer_token(bytes: &[u8], start: usize, limit: usize) -> usize {
    let starts_redacted = bytes[start..limit].len() >= 9
        && bytes[start..start + 9].eq_ignore_ascii_case(b"[REDACTED");
    let mut k = start;
    let mut saw_redacted_close = false;
    while k < limit {
        let b = bytes[k];
        // A backslash is never part of a bearer token (RFC 6750 `b64token`); in escaped
        // text it starts the `\n`, `\r` or `\"` that ends the header value.
        if b.is_ascii_whitespace()
            || b == b'"'
            || b == b'\''
            || b == b'`'
            || b == b','
            || b == b';'
            || b == b'>'
            || b == b'<'
            || b == b')'
            || b == b'}'
            || b == b'\\'
        {
            break;
        }
        if b == b'[' {
            // A marker this module wrote is one unit: at the start it is the whole value
            // (or the prefix of a glued one, checked by the caller); later it ends the
            // token, exactly as the span it replaced ended the scan before it was written.
            if let Some(n) = exact_sentinel_len_at(bytes, k, limit) {
                if k == start {
                    k += n;
                    saw_redacted_close = true;
                    continue;
                }
                break;
            }
        }
        if b == b']' {
            if starts_redacted && !saw_redacted_close {
                saw_redacted_close = true;
                k += 1;
                continue;
            }
            break;
        }
        k += 1;
    }
    tick(k - start);
    k
}

// Rule 22: Telegram bot token (\d{8,10}:AA[A-Za-z0-9_-]{33,35})
pub(super) fn match_telegram_bot_token(
    bytes: &[u8],
    i: usize,
    limit: usize,
) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) {
        return None;
    }
    if i > 0 && bytes[i - 1] == b':' {
        return None;
    }
    let mut k = i;
    while k < limit && bytes[k].is_ascii_digit() && k - i <= 11 {
        k += 1;
    }
    tick(k - i);
    let digit_len = k - i;
    if !(8..=10).contains(&digit_len) || k + 3 > limit {
        return None;
    }
    if &bytes[k..k + 3] != b":AA" {
        return None;
    }
    let rest_start = k + 3;
    let rest_end = scan_while(bytes, rest_start, limit, is_token_b64url);
    let rest_len = rest_end - rest_start;
    if !(33..=35).contains(&rest_len) {
        return None;
    }
    Some((
        Span {
            start: i,
            end: rest_end,
            rule: "telegram_bot_token",
        },
        rest_end,
    ))
}

// Rule 23: Azure Storage AccountKey=[A-Za-z0-9+/=]{40,}
pub(super) fn match_azure_account_key(
    bytes: &[u8],
    i: usize,
    limit: usize,
) -> Option<(Span, usize)> {
    if follows_word_byte(bytes, i, is_ident_byte) {
        return None;
    }
    let pfx = b"accountkey=";
    if i + pfx.len() >= limit || !bytes[i..i + pfx.len()].eq_ignore_ascii_case(pfx) {
        return None;
    }
    let val_start = i + pfx.len();
    // Base64 body `[A-Za-z0-9+/]` followed by at most two trailing `=` chars
    // so repeated `AccountKey=` strings scan in linear time.
    let mut k = scan_while(bytes, val_start, limit, |b| {
        b.is_ascii_alphanumeric() || b == b'+' || b == b'/'
    });
    let mut pad = 0usize;
    while k < limit && bytes[k] == b'=' && pad < 2 {
        k += 1;
        pad += 1;
    }
    let val_end = k;
    if val_end - val_start < 40 {
        return None;
    }
    if val_end < limit && (bytes[val_end].is_ascii_alphanumeric() || bytes[val_end] == b'=') {
        return None;
    }
    let val = std::str::from_utf8(&bytes[val_start..val_end]).ok()?;
    if is_repeated_char(val.as_bytes()) || is_benign_placeholder(val) {
        return None;
    }
    Some((
        Span {
            start: val_start,
            end: val_end,
            rule: "azure_storage_key",
        },
        val_end,
    ))
}

// Rule 24: HashiCorp Vault (hvs. / hvb. / hvr.)
pub(super) fn match_vault_token(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dot(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    if !(s.starts_with(b"hvs.") || s.starts_with(b"hvb.") || s.starts_with(b"hvr.")) {
        return None;
    }
    let end = scan_while(bytes, i + 4, limit, is_token_b64url);
    let body = &bytes[i + 4..end];
    if body.len() < 20 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "hashicorp_vault_token",
        },
        end,
    ))
}
