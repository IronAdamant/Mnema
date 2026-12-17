//! Sentinel allowlist and benign-value false-positive guards for the privacy scanner.

use super::privacy::KNOWN_RULES;
use super::privacy_context::SecretKind;
use super::privacy_tokens_helpers::is_repeated_char;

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

pub(super) fn is_env_var_ref(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix("${") {
        return rest.ends_with('}') && rest.len() >= 2;
    }
    if let Some(rest) = s.strip_prefix('$') {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    }
    if s.len() >= 3 && s.starts_with('%') && s.ends_with('%') {
        let inner = &s[1..s.len() - 1];
        return !inner.is_empty()
            && inner
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    }
    if s.starts_with("{{") && s.ends_with("}}") {
        return true;
    }
    if let Some(rest) = s.strip_prefix("env:") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    }
    false
}

const EXACT_PLACEHOLDERS: &[&str] = &[
    "127.0.0.1",
    "access_key",
    "anonymous",
    "any",
    "api_key",
    "apikey",
    "array",
    "binary",
    "bool",
    "boolean",
    "bytes",
    "change-me",
    "change_me",
    "changeme",
    "client_secret",
    "default",
    "dummy",
    "empty",
    "enter_password",
    "example",
    "f64",
    "fake",
    "false",
    "fixme",
    "guest",
    "hidden",
    "i32",
    "i64",
    "insert_here",
    "int",
    "integer",
    "localhost",
    "masked",
    "mock",
    "n/a",
    "na",
    "never",
    "nil",
    "none",
    "null",
    "nullable",
    "number",
    "object",
    "optional",
    "passwd",
    "password",
    "placeholder",
    "private_key",
    "put_key_here",
    "redacted",
    "replace-me",
    "replace_me",
    "required",
    "sample",
    "secret",
    "str",
    "string",
    "tbd",
    "test",
    "testing",
    "text",
    "todo",
    "token",
    "true",
    "u32",
    "u64",
    "undefined",
    "unknown",
    "unset",
    "usize",
    "uuid",
    "varchar",
    "void",
    "your-api-key-here",
    "your-key-here",
    "your-password-here",
    "your-secret-here",
    "your-token-here",
    "your_api_key_here",
    "your_key_here",
    "your_password_here",
    "your_secret_here",
    "your_token_here",
];

pub(super) fn is_benign_placeholder(s: &str) -> bool {
    let stripped_raw = s.trim_matches(|c| c == '<' || c == '>' || c == '{' || c == '}');
    if stripped_raw.is_empty() {
        return true;
    }

    // Angle-bracket templates like `<redacted>`, `<your-api-key>`, `<DB_PASSWORD>`.
    if s.starts_with('<')
        && s.ends_with('>')
        && stripped_raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b' ' || b == b'.')
    {
        return true;
    }

    // Repeated single character (`xxxxxxxx`, `********`, `00000000`, `........`).
    if is_repeated_char(stripped_raw.as_bytes()) {
        return true;
    }

    let bytes = stripped_raw.as_bytes();
    if bytes.contains(&b'_') || bytes.contains(&b'-') {
        const PLACEHOLDER_PREFIXES: &[&[u8]] = &[
            b"your_",
            b"your-",
            b"example_",
            b"example-",
            b"dummy_",
            b"dummy-",
            b"fake_",
            b"fake-",
            b"test_",
            b"test-",
            b"mock_",
            b"mock-",
            b"sample_",
            b"sample-",
            b"placeholder_",
            b"placeholder-",
            b"changeme_",
            b"changeme-",
            b"replace_",
            b"replace-",
            b"insert_",
            b"insert-",
        ];
        if PLACEHOLDER_PREFIXES
            .iter()
            .any(|p| bytes.len() >= p.len() && bytes[..p.len()].eq_ignore_ascii_case(p))
        {
            return true;
        }

        const PLACEHOLDER_SUFFIXES: &[&[u8]] = &[
            b"_here",
            b"-here",
            b"_placeholder",
            b"-placeholder",
            b"_example",
            b"-example",
        ];
        if PLACEHOLDER_SUFFIXES.iter().any(|p| {
            bytes.len() >= p.len() && bytes[bytes.len() - p.len()..].eq_ignore_ascii_case(p)
        }) {
            return true;
        }
    }

    // All exact placeholders are <= 24 ASCII bytes; use a stack buffer + binary search.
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

pub(super) fn looks_like_code_expression(s: &str) -> bool {
    // Rust references / lifetimes / generic types (`&str`, `Option<String>`, `Vec<u8>`)
    if s.starts_with('&') || s.contains("::") || (s.contains('<') && s.ends_with('>')) {
        return true;
    }
    // Function call (`get_secret()`, `os.getenv(...)`)
    if s.contains('(') {
        return true;
    }
    // Unquoted struct literal (`paramsKey{`, `Config{`)
    if let Some(stem) = s.strip_suffix('{') {
        if !stem.is_empty()
            && stem.split('.').all(|p| {
                !p.is_empty()
                    && (p.as_bytes()[0].is_ascii_alphabetic() || p.as_bytes()[0] == b'_')
                    && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
        {
            return true;
        }
    }
    // Unquoted array / slice indexing (`sys.argv[2`, `n.path[1`, `items[idx`)
    if let Some(bracket_pos) = s.find('[') {
        if bracket_pos > 0 {
            let base = &s[..bracket_pos];
            let index = &s[bracket_pos + 1..];
            let base_is_ident_path = base.split('.').all(|p| {
                !p.is_empty()
                    && (p.as_bytes()[0].is_ascii_alphabetic() || p.as_bytes()[0] == b'_')
                    && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            });
            let index_is_simple = !index.is_empty()
                && index
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
            if base_is_ident_path && index_is_simple {
                return true;
            }
        }
    }
    // Dotted property access (`self.password`, `config.auth.api_key`, `process.env.API_KEY`)
    if s.contains('.') && !s.contains('/') {
        let parts: Vec<&str> = s.split('.').collect();
        if parts.len() >= 2
            && parts.iter().all(|p| {
                !p.is_empty()
                    && (p.as_bytes()[0].is_ascii_alphabetic() || p.as_bytes()[0] == b'_')
                    && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
        {
            let first = parts[0].to_ascii_lowercase();
            let all_no_digits = parts.iter().all(|p| !p.bytes().any(|b| b.is_ascii_digit()));
            if all_no_digits
                || matches!(
                    first.as_str(),
                    "self"
                        | "this"
                        | "config"
                        | "cfg"
                        | "settings"
                        | "env"
                        | "process"
                        | "os"
                        | "req"
                        | "request"
                        | "ctx"
                        | "context"
                        | "args"
                        | "opts"
                        | "options"
                        | "params"
                        | "state"
                        | "app"
                        | "client"
                        | "server"
                )
            {
                return true;
            }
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
        for w in EXACT_PLACEHOLDERS.windows(2) {
            assert!(
                w[0] < w[1],
                "EXACT_PLACEHOLDERS out of order: {:?} >= {:?}",
                w[0],
                w[1]
            );
        }
    }
}
