//! Sentinel allowlist and benign-value false-positive guards for the privacy scanner.

use super::privacy::KNOWN_RULES;
use super::privacy_context::SecretKind;
use super::privacy_tokens_helpers::{fast_shannon_entropy, is_repeated_char};

pub(super) fn trim_ascii_quote_pair(s: &str) -> &str {
    if s.len() >= 2 {
        let bytes = s.as_bytes();
        let first = bytes[0];
        let last = bytes[bytes.len() - 1];
        if (first == b'"' && last == b'"')
            || (first == b'\'' && last == b'\'')
            || (first == b'`' && last == b'`')
        {
            return &s[1..s.len() - 1];
        }
    }
    s
}

/// Returns `true` only for exact `[REDACTED]` or `[REDACTED:<known_rule>]`.
pub(super) fn is_exact_redacted_sentinel(s: &str) -> bool {
    if s == "[REDACTED]" {
        return true;
    }
    if let Some(rest) = s.strip_prefix("[REDACTED:") {
        if let Some(rule) = rest.strip_suffix(']') {
            return KNOWN_RULES.contains(&rule);
        }
    }
    false
}

/// If `s` starts with `[REDACTED` (case-insensitive) and is not an exact emitted sentinel,
/// returns the glued remainder (everything after `[REDACTED...]` or after `[REDACTED`).
pub(super) fn strip_glued_redacted_prefix(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.len() < 9 || !bytes[..9].eq_ignore_ascii_case(b"[REDACTED") {
        return None;
    }
    if is_exact_redacted_sentinel(s) {
        return None;
    }
    if let Some(close_idx) = bytes[9..].iter().position(|&b| b == b']') {
        let inner_bytes = &bytes[9..9 + close_idx];
        if inner_bytes.contains(&b'[') {
            return Some(&s[9..]);
        }
        let after = &s[9 + close_idx + 1..];
        if !after.is_empty() {
            return Some(after);
        }
        // `[REDACTED:<arbitrary_non_known_payload>]` — treat inner payload as smuggled secret.
        let inner = &s[9..9 + close_idx];
        return Some(inner);
    }
    Some(&s[9..])
}

/// Remove exact emitted `[REDACTED]` and `[REDACTED:<known_rule>]` sentinels from `s`,
/// leaving any non-sentinel payload intact for evaluation.
pub(super) fn strip_exact_redacted_sentinels(s: &str) -> String {
    if !s.contains("[REDACTED") {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'[' && bytes[i..].starts_with(b"[REDACTED") {
            if let Some(close_rel) = bytes[i + 9..].iter().position(|&b| b == b']') {
                let end = i + 9 + close_rel + 1;
                if is_exact_redacted_sentinel(&s[i..end]) {
                    i = end;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Returns `true` if `word` is a clean identifier word: `[A-Z]+[0-9]*`,
/// `[a-z]+[0-9]*`, or TitleCase `[A-Z][a-z]+` (rejecting random mixed-case/digit secrets).
fn is_clean_ident_word(word: &str) -> bool {
    let b = word.as_bytes();
    if b.is_empty() || !b[0].is_ascii_alphabetic() {
        return false;
    }
    let alpha_end = b.iter().take_while(|c| c.is_ascii_alphabetic()).count();
    let letters = &b[..alpha_end];
    let trailing = &b[alpha_end..];
    if !trailing.iter().all(|c| c.is_ascii_digit()) {
        return false;
    }
    if letters.iter().all(|c| c.is_ascii_uppercase())
        || letters.iter().all(|c| c.is_ascii_lowercase())
    {
        return true;
    }
    trailing.is_empty()
        && letters.len() >= 2
        && letters[0].is_ascii_uppercase()
        && letters[1..].iter().all(|c| c.is_ascii_lowercase())
}

/// Validates an environment variable identifier (e.g. `OPENAI_API_KEY`, `DB_PASS`,
/// `vault_jwt_secret`), rejecting arbitrary high-entropy secrets or symbol payloads.
pub(super) fn is_env_var_name(name: &str) -> bool {
    let b = name.as_bytes();
    if b.is_empty() || b.len() > 128 || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return false;
    }
    if !b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_') {
        return false;
    }
    let mut words = 0usize;
    for w in name.split('_') {
        if w.is_empty() {
            continue;
        }
        if !is_clean_ident_word(w) {
            return false;
        }
        words += 1;
    }
    if words == 0 {
        return false;
    }
    // Reject single unbroken long random alpha strings (`KMPVQNLRXYZWBCFD`).
    if words == 1 && !name.contains('_') && name.len() >= 12 && fast_shannon_entropy(name) >= 3.6 {
        return false;
    }
    true
}

/// Validates a dotted/underscore/hyphen template path inside `${...}` or `{{...}}`.
fn is_template_var_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return false;
    }
    trimmed.split('.').all(|seg| {
        !seg.is_empty()
            && seg
                .split('-')
                .all(|part| !part.is_empty() && is_env_var_name(part))
    })
}

pub(super) fn is_env_var_ref(s: &str) -> bool {
    if let Some(inner) = s.strip_prefix("${").and_then(|r| r.strip_suffix('}')) {
        return is_template_var_path(inner);
    }
    if let Some(rest) = s.strip_prefix('$') {
        return is_env_var_name(rest);
    }
    if s.len() >= 3 && s.starts_with('%') && s.ends_with('%') {
        return is_env_var_name(&s[1..s.len() - 1]);
    }
    if let Some(inner) = s.strip_prefix("{{").and_then(|r| r.strip_suffix("}}")) {
        return is_template_var_path(inner);
    }
    if let Some(rest) = s.strip_prefix("env:") {
        return is_env_var_name(rest);
    }
    false
}

#[rustfmt::skip]
const EXACT_PLACEHOLDERS: &[&str] = &[
    "127.0.0.1", "access_key", "anonymous", "any", "api_key", "apikey", "array", "binary",
    "bool", "boolean", "bytes", "change-me", "change_me", "changeme", "client_secret", "default",
    "dummy", "empty", "enter_password", "example", "f64", "fake", "false", "fixme", "guest",
    "hidden", "i32", "i64", "insert_here", "int", "integer", "localhost", "masked", "mock",
    "n/a", "na", "never", "nil", "none", "null", "nullable", "number", "object", "optional",
    "passwd", "password", "placeholder", "private_key", "put_key_here", "redacted", "replace-me",
    "replace_me", "required", "sample", "secret", "str", "string", "tbd", "test", "testing",
    "text", "todo", "token", "true", "u32", "u64", "undefined", "unknown", "unset", "usize",
    "uuid", "varchar", "void", "your-api-key-here", "your-key-here", "your-password-here",
    "your-secret-here", "your-token-here", "your_api_key_here", "your_key_here",
    "your_password_here", "your_secret_here", "your_token_here",
];

fn is_angle_placeholder_label(s: &str) -> bool {
    let Some(inner) = s.strip_prefix('<').and_then(|r| r.strip_suffix('>')) else {
        return false;
    };
    if inner.is_empty()
        || inner.len() > 64
        || !inner
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || matches!(b, b'_' | b'-' | b' '))
        || !inner.bytes().any(|b| matches!(b, b'_' | b'-' | b' '))
    {
        return false;
    }
    let words: Vec<&str> = inner
        .split(['_', '-', ' '])
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return false;
    }
    if words
        .iter()
        .all(|w| w.bytes().all(|b| b.is_ascii_uppercase()))
    {
        return true;
    }
    let clean_case = words.iter().all(|w| {
        let b = w.as_bytes();
        b.iter().all(|c| c.is_ascii_lowercase())
            || (b.len() >= 2
                && b[0].is_ascii_uppercase()
                && b[1..].iter().all(|c| c.is_ascii_lowercase()))
    });
    const LABELS: &[&str] = &[
        "your", "my", "enter", "insert", "put", "replace", "here", "pass", "pwd", "value",
    ];
    clean_case
        && words.iter().any(|w| {
            let lw = w.to_ascii_lowercase();
            LABELS.contains(&lw.as_str()) || EXACT_PLACEHOLDERS.binary_search(&lw.as_str()).is_ok()
        })
}

#[rustfmt::skip]
const COMPOUND_PREFIX_WORDS: &[&str] = &[
    "your", "example", "dummy", "fake", "test", "mock", "sample", "placeholder", "changeme",
    "replace", "insert",
];
const COMPOUND_SUFFIX_WORDS: &[&str] = &["here", "placeholder", "example"];
#[rustfmt::skip]
const PLACEHOLDER_LABEL_WORDS: &[&str] = &[
    "access", "admin", "api", "app", "auth", "bar", "baz", "client", "cred", "credential",
    "credentials", "creds", "data", "database", "db", "demo", "dev", "enter", "foo", "jwt", "key",
    "local", "master", "my", "oauth", "pass", "passwd", "password", "private", "put", "pwd", "qux",
    "secret", "session", "signing", "str", "string", "the", "token", "user", "val", "value",
    "with",
];

fn is_known_placeholder_word(lower: &str) -> bool {
    PLACEHOLDER_LABEL_WORDS.binary_search(&lower).is_ok()
        || COMPOUND_PREFIX_WORDS.contains(&lower)
        || COMPOUND_SUFFIX_WORDS.contains(&lower)
        || EXACT_PLACEHOLDERS.binary_search(&lower).is_ok()
}

/// Accepts compound placeholder tokens (e.g. `your_api_key_here`, `test_token`, `db_password_example`)
/// while rejecting real high-entropy secrets disguised with placeholder prefixes or suffixes.
fn is_compound_placeholder(stripped_raw: &str) -> bool {
    let bytes = stripped_raw.as_bytes();
    if bytes.len() > 48
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
    {
        return false;
    }
    let parts: Vec<&str> = stripped_raw.split(['_', '-']).collect();
    if parts.len() < 2 || parts.len() > 5 || parts.iter().any(|p| p.is_empty()) {
        return false;
    }
    let has_prefix = COMPOUND_PREFIX_WORDS
        .iter()
        .any(|p| parts[0].eq_ignore_ascii_case(p));
    let has_suffix = COMPOUND_SUFFIX_WORDS
        .iter()
        .any(|p| parts[parts.len() - 1].eq_ignore_ascii_case(p));
    if !has_prefix && !has_suffix {
        return false;
    }
    let start = usize::from(has_prefix);
    let end = parts.len().saturating_sub(usize::from(has_suffix));
    if start >= end {
        return true;
    }
    let inner = &parts[start..end];
    let mut total_digits = 0usize;
    let mut all_known = true;
    for &w in inner {
        let wb = w.as_bytes();
        if wb.iter().all(u8::is_ascii_digit) {
            if wb.len() > 3 {
                return false;
            }
            total_digits += wb.len();
            continue;
        }
        if !is_clean_ident_word(w) {
            return false;
        }
        let alpha_end = wb.iter().take_while(|c| c.is_ascii_alphabetic()).count();
        let digits = wb.len() - alpha_end;
        if digits > 3 {
            return false;
        }
        total_digits += digits;
        if !is_known_placeholder_word(&w[..alpha_end].to_ascii_lowercase()) {
            all_known = false;
        }
    }
    if total_digits > 3 {
        return false;
    }
    all_known || {
        let remainder = inner.join("_");
        total_digits == 0 && remainder.len() <= 8 && fast_shannon_entropy(&remainder) < 2.5
    }
}

pub(super) fn is_benign_placeholder(s: &str) -> bool {
    let stripped_raw = s.trim_matches(|c| c == '<' || c == '>' || c == '{' || c == '}');
    if stripped_raw.is_empty()
        || is_angle_placeholder_label(s)
        || is_repeated_char(stripped_raw.as_bytes())
        || is_compound_placeholder(stripped_raw)
    {
        return true;
    }

    // All exact placeholders are <= 24 ASCII bytes; use a stack buffer + binary search.
    let bytes = stripped_raw.as_bytes();
    if bytes.len() > 24 || !stripped_raw.is_ascii() {
        return false;
    }
    let mut lower_buf = [0u8; 24];
    for (idx, &b) in bytes.iter().enumerate() {
        lower_buf[idx] = b.to_ascii_lowercase();
    }
    let stripped = match std::str::from_utf8(&lower_buf[..bytes.len()]) {
        Ok(v) => v,
        Err(_) => return false,
    };

    EXACT_PLACEHOLDERS.binary_search(&stripped).is_ok()
}

/// Standard 8-4-4-4-12 hyphenated UUID.
pub(super) fn is_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (idx, &ch) in b.iter().enumerate() {
        if idx == 8 || idx == 13 || idx == 18 || idx == 23 {
            if ch != b'-' {
                return false;
            }
        } else if !ch.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

pub(super) fn looks_like_public_url(s: &str) -> bool {
    let b = s.as_bytes();
    let is_http = (b.len() >= 7 && b[..7].eq_ignore_ascii_case(b"http://"))
        || (b.len() >= 8 && b[..8].eq_ignore_ascii_case(b"https://"));
    is_http && !s.contains('@')
}

pub(super) fn looks_like_file_path(s: &str) -> bool {
    if !s.contains('/') {
        return false;
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~'))
    {
        return false;
    }
    let slash_count = s.bytes().filter(|&b| b == b'/').count();
    let bytes = s.as_bytes();
    const EXTENSIONS: &[&[u8]] = &[
        b".pem", b".key", b".crt", b".cer", b".pub", b".json", b".toml", b".yaml", b".yml",
        b".env", b".txt", b".conf", b".cfg", b".p12", b".pfx", b".der", b".jks", b".rs", b".py",
        b".cbl", b".png", b".jpg", b".svg", b".html", b".css", b".js", b".md",
    ];
    let has_ext = EXTENSIONS.iter().any(|ext| {
        bytes.len() >= ext.len() && bytes[bytes.len() - ext.len()..].eq_ignore_ascii_case(ext)
    });
    if s.starts_with('/') || s.starts_with("./") || s.starts_with("../") || s.starts_with("~/") {
        return slash_count >= 2 || has_ext;
    }
    slash_count >= 1 && has_ext
}

fn is_dotted_ident_path(s: &str) -> bool {
    !s.is_empty()
        && s.split('.').all(|p| {
            !p.is_empty()
                && (p.as_bytes()[0].is_ascii_alphabetic() || p.as_bytes()[0] == b'_')
                && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        })
}

pub(super) fn looks_like_code_expression(s: &str) -> bool {
    // Rust references / lifetimes / generic types (`&str`, `Option<String>`, `Vec<u8>`)
    if s.starts_with('&') || s.contains("::") || s.contains('(') {
        return true;
    }
    if let Some(lt) = s.find('<') {
        if lt > 0 && s.ends_with('>') && is_dotted_ident_path(&s[..lt]) {
            return true;
        }
    }
    // Unquoted struct literal (`paramsKey{`, `Config{`)
    if let Some(stem) = s.strip_suffix('{') {
        if is_dotted_ident_path(stem) {
            return true;
        }
    }
    // Unquoted array / slice indexing (`sys.argv[2`, `n.path[1`, `items[idx`)
    if let Some((base, index)) = s.split_once('[') {
        if is_dotted_ident_path(base)
            && !index.is_empty()
            && index
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return true;
        }
    }
    // Dotted property access (`self.password`, `config.auth.api_key`, `process.env.API_KEY`)
    if s.contains('.') && !s.contains('/') && is_dotted_ident_path(s) {
        let mut parts = s.split('.');
        let first = parts.next().unwrap_or("").to_ascii_lowercase();
        let all_no_digits = !s.bytes().any(|b| b.is_ascii_digit());
        const ROOTS: &[&str] = &[
            "self", "this", "config", "cfg", "settings", "env", "process", "os", "req", "request",
            "ctx", "context", "args", "opts", "options", "params", "state", "app", "client",
            "server",
        ];
        if all_no_digits || ROOTS.contains(&first.as_str()) {
            return true;
        }
    }
    false
}

pub(super) fn looks_like_code_identifier(s: &str, kind: SecretKind) -> bool {
    let bytes = s.as_bytes();
    // Pure lowercase snake_case (`user_auth_handler`, `default_key_name`) with no digits.
    if bytes.contains(&b'_') && bytes.iter().all(|&b| b.is_ascii_lowercase() || b == b'_') {
        return true;
    }
    // Pure SCREAMING_SNAKE_CASE constant (`DEFAULT_API_KEY`, `MAX_TOKEN_LEN`) with no digits.
    if bytes.contains(&b'_') && bytes.iter().all(|&b| b.is_ascii_uppercase() || b == b'_') {
        return true;
    }
    // Pure COBOL SCREAMING-KEBAB (`WS-CUSTOMER-KEY`, `FD-RECORD-TOKEN`) with no digits.
    if bytes.contains(&b'-') && bytes.iter().all(|&b| b.is_ascii_uppercase() || b == b'-') {
        return true;
    }
    // Single lowercase ASCII dictionary word under 20 chars (`authentication`, `configuration`).
    if kind != SecretKind::Password
        && bytes.len() < 20
        && bytes.iter().all(|&b| b.is_ascii_lowercase())
    {
        return true;
    }
    false
}

pub(super) fn looks_like_english_sentence(s: &str) -> bool {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() < 4 {
        return false;
    }
    words.iter().all(|w| {
        !w.is_empty()
            && w.bytes().all(|b| {
                b.is_ascii_lowercase() || matches!(b, b'.' | b',' | b'!' | b'?' | b'\'' | b'-')
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_placeholders_table_is_strictly_sorted() {
        for (name, tbl) in [
            ("EXACT_PLACEHOLDERS", EXACT_PLACEHOLDERS),
            ("PLACEHOLDER_LABEL_WORDS", PLACEHOLDER_LABEL_WORDS),
        ] {
            for w in tbl.windows(2) {
                assert!(w[0] < w[1], "{name} out of order: {:?} >= {:?}", w[0], w[1]);
            }
        }
    }
}
