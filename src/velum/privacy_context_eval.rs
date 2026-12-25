//! Pass 3 key classification and value redaction evaluation.

use super::privacy::tick;
use super::privacy_context::SecretKind;
use super::privacy_placeholders::{
    is_benign_placeholder, is_env_var_ref, is_exact_redacted_sentinel, is_uuid,
    looks_like_code_expression, looks_like_code_identifier, looks_like_english_sentence,
    looks_like_file_path, looks_like_public_url, strip_exact_redacted_sentinels,
    strip_glued_redacted_prefix, trim_ascii_quote_pair,
};
use super::privacy_tokens_helpers::fast_shannon_entropy;

/// Zero-allocation classifier for sensitive assignment keys.
/// Splits on `_`, `-`, `.`, and camelCase boundaries using fixed stack buffers
/// so metadata keys like `password_length`, `token_count`, `public_key`,
/// `primary_key`, and `cache_key` do not false-positive.
pub(super) fn classify_sensitive_ident(ident: &str) -> Option<SecretKind> {
    // Allow version/index suffixes like `prod_key_2026` or `auth_token_2`.
    let trimmed = ident.trim_end_matches(|c: char| c.is_ascii_digit());
    let base = if trimmed.len() < ident.len() {
        trimmed.trim_end_matches(['_', '-'])
    } else {
        ident
    };
    let bytes = base.as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    // O(1) fast-reject on final ASCII letter.
    let last_byte = bytes[bytes.len() - 1].to_ascii_lowercase();
    if !matches!(last_byte, b'd' | b's' | b'e' | b't' | b'n' | b'y') {
        return None;
    }

    let mut prev_buf = [0u8; 24];
    let mut prev_len = 0usize;
    let mut has_prev = false;
    let mut cur_buf = [0u8; 24];
    let mut cur_len = 0usize;
    let mut cur_overflow = false;

    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'_' || b == b'-' || b == b'.' {
            if cur_len > 0 || cur_overflow {
                if !cur_overflow {
                    prev_buf[..cur_len].copy_from_slice(&cur_buf[..cur_len]);
                    prev_len = cur_len;
                    has_prev = true;
                } else {
                    has_prev = false;
                    prev_len = 0;
                }
                cur_len = 0;
                cur_overflow = false;
            }
            continue;
        }
        // Split camelCase (`apiKey` -> `api`, `key`; `JWTKey` -> `jwt`, `key`).
        if b.is_ascii_uppercase() && (cur_len > 0 || cur_overflow) {
            let prev_b = bytes[idx - 1];
            let next_is_lower = idx + 1 < bytes.len() && bytes[idx + 1].is_ascii_lowercase();
            if prev_b.is_ascii_lowercase() || (prev_b.is_ascii_uppercase() && next_is_lower) {
                if !cur_overflow {
                    prev_buf[..cur_len].copy_from_slice(&cur_buf[..cur_len]);
                    prev_len = cur_len;
                    has_prev = true;
                } else {
                    has_prev = false;
                    prev_len = 0;
                }
                cur_len = 0;
                cur_overflow = false;
            }
        }
        if cur_len < cur_buf.len() {
            cur_buf[cur_len] = b.to_ascii_lowercase();
            cur_len += 1;
        } else {
            cur_overflow = true;
        }
    }

    if cur_overflow || cur_len == 0 {
        return None;
    }
    let last = std::str::from_utf8(&cur_buf[..cur_len]).ok()?;
    let prev = if has_prev {
        std::str::from_utf8(&prev_buf[..prev_len]).ok()
    } else {
        None
    };

    classify_key_parts(last, prev)
}

fn classify_key_parts(last: &str, prev: Option<&str>) -> Option<SecretKind> {
    match last {
        "password" | "passwd" | "pwd" | "passphrase" | "dbpass" | "userpass" | "adminpass" => {
            Some(SecretKind::Password)
        }
        "pass" => matches!(
            prev,
            Some(
                "db" | "database"
                    | "dbms"
                    | "sql"
                    | "mysql"
                    | "pg"
                    | "postgres"
                    | "redis"
                    | "mongo"
                    | "smtp"
                    | "mail"
                    | "ftp"
                    | "ssh"
                    | "admin"
                    | "root"
                    | "user"
                    | "auth"
                    | "login"
                    | "proxy"
                    | "ldap"
                    | "vpn"
                    | "wifi"
                    | "keystore"
                    | "truststore"
            )
        )
        .then_some(SecretKind::Password),
        "secret" | "clientsecret" | "jwtsecret" | "appsecret" => {
            if matches!(
                prev,
                Some("has" | "is" | "use" | "enable" | "allow" | "require")
            ) {
                None
            } else {
                Some(SecretKind::Secret)
            }
        }
        "token" | "authtoken" | "accesstoken" | "refreshtoken" | "sessiontoken" | "apitoken" => {
            if matches!(
                prev,
                Some(
                    "page"
                        | "next"
                        | "prev"
                        | "pagination"
                        | "continuation"
                        | "cancel"
                        | "cancellation"
                        | "sync"
                        | "cursor"
                        | "lex"
                        | "lexer"
                        | "parse"
                        | "parser"
                        | "ast"
                        | "syntax"
                        | "has"
                        | "is"
                        | "max"
                        | "min"
                )
            ) {
                None
            } else {
                Some(SecretKind::Token)
            }
        }
        "apikey" | "accesskey" | "privatekey" | "signingkey" | "secretkey" | "encryptionkey"
        | "masterkey" => Some(SecretKind::Key),
        "key" => {
            if matches!(
                prev,
                Some(
                    "public"
                        | "pub"
                        | "primary"
                        | "foreign"
                        | "sort"
                        | "partition"
                        | "shard"
                        | "cache"
                        | "map"
                        | "hash"
                        | "hot"
                        | "shortcut"
                        | "translation"
                        | "i18n"
                        | "locale"
                        | "label"
                        | "display"
                        | "column"
                        | "field"
                        | "index"
                        | "idempotency"
                        | "dedup"
                        | "grouping"
                        | "lookup"
                        | "routing"
                        | "metric"
                        | "object"
                        | "keyboard"
                        | "key"
                        | "press"
                )
            ) {
                None
            } else {
                Some(SecretKind::Key)
            }
        }
        _ => None,
    }
}

pub(super) fn should_redact_context_value(
    raw_val: &str,
    kind: SecretKind,
    is_quoted: bool,
) -> bool {
    tick(raw_val.len());
    let trimmed_ws = raw_val.trim();
    if trimmed_ws.is_empty() {
        return false;
    }

    // Idempotency: exact `[REDACTED]` or `[REDACTED:<known_rule>]` is already redacted.
    if is_exact_redacted_sentinel(trimmed_ws) {
        return false;
    }

    // Strip leading/trailing non-ASCII padding and surrounding quotes so Unicode padding
    // cannot dilute Shannon entropy.
    let mut core = trimmed_ws.trim_matches(|c: char| !c.is_ascii() || c.is_ascii_whitespace());
    core = trim_ascii_quote_pair(core);
    if is_exact_redacted_sentinel(core) {
        return false;
    }

    // Reject `[REDACTED` prefix gluing attempts (`[REDACTED]MyS3cr3t!`, `[REDACTED:fake]xK9mP2vQ`,
    // `[REDACTED_MySecret`) while keeping exact emitted sentinels idempotent.
    if let Some(remainder) = strip_glued_redacted_prefix(core) {
        let rem_stripped = strip_exact_redacted_sentinels(remainder);
        let rem_core = rem_stripped
            .trim_matches(|c: char| !c.is_ascii() || c.is_ascii_whitespace())
            .trim_start_matches([':', '-', '_']);
        if !rem_core.is_empty() && !is_benign_placeholder(rem_core) && !is_env_var_ref(rem_core) {
            return true;
        }
        return false;
    }

    // Handle pure non-ASCII secrets when stripping non-ASCII edges leaves nothing.
    let raw_eval = if core.is_empty() { trimmed_ws } else { core };

    // Preserve idempotency when Pass 2 already redacted an embedded token inside a composite
    // assignment value, while still catching real secrets glued beside an emitted sentinel.
    let had_embedded_sentinel = raw_eval.contains("[REDACTED");
    let sentinel_stripped = if had_embedded_sentinel {
        Some(strip_exact_redacted_sentinels(raw_eval))
    } else {
        None
    };
    let eval_str = match &sentinel_stripped {
        Some(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return false;
            }
            trimmed
        }
        None => raw_eval,
    };

    // Benign false-positive guards.
    if is_env_var_ref(eval_str)
        || is_benign_placeholder(eval_str)
        || is_uuid(eval_str)
        || looks_like_public_url(eval_str)
        || looks_like_file_path(eval_str)
    {
        return false;
    }

    if !is_quoted && looks_like_code_expression(eval_str) {
        return false;
    }

    // Guard against multi-word English prose sentences while still catching
    // space-separated auth schemes (`Bearer <tok>`, `Basic <b64>`, `hmac <hex>`).
    if eval_str.bytes().any(|b| b.is_ascii_whitespace()) {
        match kind {
            SecretKind::Token | SecretKind::Secret | SecretKind::Key => {
                return has_secret_token_in_spaced_value(eval_str, kind);
            }
            SecretKind::Password => {
                if looks_like_english_sentence(eval_str) {
                    return false;
                }
            }
        }
    }

    // Minimum length & character-class sanity checks.
    let char_len = eval_str.chars().count();
    let has_digit = eval_str.bytes().any(|b| b.is_ascii_digit());
    let has_upper = eval_str.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = eval_str.bytes().any(|b| b.is_ascii_lowercase());
    let has_symbol = eval_str
        .bytes()
        .any(|b| b.is_ascii_punctuation() && b != b'_' && b != b'-');
    let class_count =
        (has_digit as u8) + (has_upper as u8) + (has_lower as u8) + (has_symbol as u8);

    match kind {
        SecretKind::Password => {
            if char_len < 6 {
                return false;
            }
            if char_len < 8 && class_count < 2 {
                return false;
            }
        }
        SecretKind::Token | SecretKind::Secret | SecretKind::Key => {
            if char_len < 8 {
                return false;
            }
        }
    }

    // Guard against normal code identifiers and single dictionary words
    // when there are no digits/mixed-case/special chars.
    if looks_like_code_identifier(eval_str, kind) {
        return false;
    }

    // Shannon entropy threshold (never include emitted sentinels in entropy).
    let entropy = if had_embedded_sentinel || eval_str.len() == trimmed_ws.len() {
        fast_shannon_entropy(eval_str)
    } else {
        fast_shannon_entropy(eval_str).max(fast_shannon_entropy(trimmed_ws))
    };
    entropy >= kind.entropy_threshold()
}

fn is_auth_scheme_prefix(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "bearer"
            | "basic"
            | "token"
            | "apikey"
            | "api-key"
            | "hmac"
            | "digest"
            | "oauth"
            | "bot"
            | "ssws"
            | "mac"
            | "jwt"
            | "key"
            | "secret"
            | "sha256"
            | "sha512"
            | "hmac-sha256"
            | "hmac-sha512"
            | "aws4-hmac-sha256"
    )
}

fn is_ssh_public_key_prefix(tok: &str) -> bool {
    matches!(
        tok,
        "ssh-rsa"
            | "ssh-ed25519"
            | "ssh-dss"
            | "ecdsa-sha2-nistp256"
            | "ecdsa-sha2-nistp384"
            | "ecdsa-sha2-nistp521"
            | "sk-ssh-ed25519@openssh.com"
            | "sk-ecdsa-sha2-nistp256@openssh.com"
    )
}

fn looks_like_prose_or_camel_word(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.is_empty() {
        return true;
    }
    if b.len() < 20 && b.iter().all(|c| c.is_ascii_lowercase() || *c == b'-') {
        return true;
    }
    if b.iter().all(u8::is_ascii_alphabetic) {
        if b.len() < 16 && b.iter().all(u8::is_ascii_uppercase) {
            return true;
        }
        let mut uppers = 0usize;
        let mut clean_camel = true;
        for (idx, &ch) in b.iter().enumerate() {
            if ch.is_ascii_uppercase() {
                uppers += 1;
                if idx + 2 >= b.len()
                    || !b[idx + 1].is_ascii_lowercase()
                    || !b[idx + 2].is_ascii_lowercase()
                {
                    clean_camel = false;
                    break;
                }
            }
        }
        if clean_camel && uppers <= 3 {
            return true;
        }
    }
    false
}

fn is_spaced_secret_token(tok: &str, kind: SecretKind, scheme_prefixed: bool) -> bool {
    let char_len = tok.chars().count();
    let min_len = if scheme_prefixed { 8 } else { 12 };
    if char_len < min_len {
        return false;
    }
    if is_env_var_ref(tok)
        || is_benign_placeholder(tok)
        || is_uuid(tok)
        || looks_like_public_url(tok)
        || looks_like_file_path(tok)
        || looks_like_code_identifier(tok, kind)
        || is_exact_redacted_sentinel(tok)
        || looks_like_prose_or_camel_word(tok)
    {
        return false;
    }
    let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
    let has_upper = tok.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = tok.bytes().any(|b| b.is_ascii_lowercase());
    let has_symbol = tok
        .bytes()
        .any(|b| b.is_ascii_punctuation() && b != b'_' && b != b'-');
    let class_count =
        (has_digit as u8) + (has_upper as u8) + (has_lower as u8) + (has_symbol as u8);
    if class_count < 2 && char_len < 20 {
        return false;
    }
    fast_shannon_entropy(tok) >= kind.entropy_threshold()
}

fn has_secret_token_in_spaced_value(eval_str: &str, kind: SecretKind) -> bool {
    if looks_like_english_sentence(eval_str) {
        return false;
    }
    let mut iter = eval_str.split_ascii_whitespace();
    let Some(first) = iter.next() else {
        return false;
    };
    if is_ssh_public_key_prefix(first) {
        return false;
    }
    let scheme_prefixed = is_auth_scheme_prefix(first);
    for (idx, raw) in std::iter::once(first).chain(iter).enumerate() {
        if idx == 0 && scheme_prefixed {
            continue;
        }
        let cleaned = raw.trim_matches(|c: char| matches!(c, ',' | ';' | '"' | '\'' | '(' | ')'));
        let tok = cleaned
            .split_once('=')
            .and_then(|(k, v)| {
                let v = v.trim_matches(|c: char| matches!(c, '"' | '\''));
                (!k.is_empty()
                    && v.len() >= 8
                    && !v.bytes().all(|b| b == b'=')
                    && k.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
                .then_some(v)
            })
            .unwrap_or(cleaned);
        if is_spaced_secret_token(tok, kind, scheme_prefixed) {
            return true;
        }
    }
    false
}
