//! Pass 2 URL credential, webhook, and Discord bot token matchers.

use super::privacy::{tick, Span};
use super::privacy_placeholders::is_exact_redacted_sentinel;
use super::privacy_tokens_helpers::{
    follows_word_byte, is_left_boundary_no_dot, is_repeated_char, is_token_alnum, is_token_b64url,
    scan_while,
};

// Rule 15: URL/DB embedded credentials (scheme://user:pass@host)
fn match_url_scheme_len(s: &[u8]) -> usize {
    if s.len() < 7 {
        return 0;
    }
    match s[0].to_ascii_lowercase() {
        b'h' => {
            if s.len() >= 8 && s[..8].eq_ignore_ascii_case(b"https://") {
                8
            } else if s[..7].eq_ignore_ascii_case(b"http://") {
                7
            } else {
                0
            }
        }
        b'p' => {
            if s.len() >= 13 && s[..13].eq_ignore_ascii_case(b"postgresql://") {
                13
            } else if s.len() >= 11 && s[..11].eq_ignore_ascii_case(b"postgres://") {
                11
            } else {
                0
            }
        }
        b'm' => {
            if s.len() >= 14 && s[..14].eq_ignore_ascii_case(b"mongodb+srv://") {
                14
            } else if s.len() >= 10 && s[..10].eq_ignore_ascii_case(b"mongodb://") {
                10
            } else if s.len() >= 8 && s[..8].eq_ignore_ascii_case(b"mysql://") {
                8
            } else {
                0
            }
        }
        b'r' => {
            if s.len() >= 9 && s[..9].eq_ignore_ascii_case(b"rediss://") {
                9
            } else if s.len() >= 8 && s[..8].eq_ignore_ascii_case(b"redis://") {
                8
            } else {
                0
            }
        }
        b'a' => {
            if s.len() >= 8 && s[..8].eq_ignore_ascii_case(b"amqps://") {
                8
            } else if s[..7].eq_ignore_ascii_case(b"amqp://") {
                7
            } else {
                0
            }
        }
        _ => 0,
    }
}

pub(super) fn match_url_credentials(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if follows_word_byte(bytes, i, |b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let scheme_len = match_url_scheme_len(&bytes[i..limit]);
    if scheme_len == 0 {
        return None;
    }

    let auth_start = i + scheme_len;
    let mut k = auth_start;
    let mut last_at: Option<usize> = None;
    let mut best_at: Option<(usize, usize)> = None;
    let mut saw_colon = false;

    // Scan authority only (never crosses `/`, `?`, `#`, whitespace, unescaped quotes, parens,
    // or newline/tab escapes). Permits JSON-escaped `\\` / `\"` / `\/` and `<`, `>`, `{`, `}`
    // inside the password portion; once past `@` + a likely URL host, structural delimiters
    // terminate the authority so adjacent HTML, JSON paths, or trailing `@` cannot cause
    // over-redaction or fail-open leaks.
    while k < limit {
        let b = bytes[k];
        if b == b'\\' {
            if let Some(at) = last_at {
                if is_valid_url_host(&bytes[at + 1..k]) {
                    break;
                }
            }
            if k + 1 < limit && matches!(bytes[k + 1], b'\\' | b'"' | b'/') {
                k += 2;
                continue;
            }
            break;
        }
        if matches!(b, b'<' | b'>' | b'{' | b'}') {
            if !saw_colon {
                break;
            }
            if let Some(at) = last_at {
                if is_likely_url_host(&bytes[at + 1..k], b, &bytes[k..limit]) {
                    break;
                }
            }
            k += 1;
            continue;
        }
        if b == b'/'
            || b == b'?'
            || b == b'#'
            || b.is_ascii_whitespace()
            || b == b'"'
            || b == b'\''
            || b == b'`'
            || b == b')'
            || b == b'('
            || b == b','
            || b == b';'
        {
            break;
        }
        if b == b':' {
            saw_colon = true;
        } else if b == b'@' {
            if let Some(prev_at) = last_at {
                if let Some(host_end) = valid_host_end(bytes, prev_at, k) {
                    best_at = Some((prev_at, host_end));
                }
            }
            last_at = Some(k);
        }
        k += 1;
    }
    let scan_end = k;
    tick(scan_end - auth_start);
    let (at_pos, auth_end) = last_at
        .and_then(|at| valid_host_end(bytes, at, scan_end).map(|end| (at, end)))
        .or(best_at)?;

    // Require `user:pass` before `@` (first `:` separates user and pass).
    let userinfo = &bytes[auth_start..at_pos];
    let colon_rel = userinfo.iter().position(|&b| b == b':')?;
    let user = &userinfo[..colon_rel];
    let pass = &userinfo[colon_rel + 1..];
    if user.is_empty() || pass.is_empty() {
        return None;
    }
    // Skip obvious template placeholders (`$ENV_VAR`, `${ENV_VAR}`, `<placeholder>`, `***`)
    // or exact already-redacted sentinels; do NOT skip real passwords starting with `$` or `<`.
    let pass_str = std::str::from_utf8(pass).ok();
    let pass_is_exact_redacted = pass_str.is_some_and(is_exact_redacted_sentinel);
    let pass_is_env_template = pass_str.is_some_and(is_url_env_template);
    let pass_is_angle_placeholder = pass_str.is_some_and(is_url_angle_placeholder);
    if pass_is_env_template
        || pass_is_angle_placeholder
        || pass_is_exact_redacted
        || userinfo == b"[REDACTED:url_credentials]"
        || is_repeated_char(pass) && pass[0] == b'*'
    {
        return None;
    }

    Some((
        Span {
            start: auth_start,
            end: at_pos,
            rule: "url_credentials",
        },
        auth_end,
    ))
}

fn is_valid_url_host(host: &[u8]) -> bool {
    !host.is_empty()
        && host.iter().any(|&b| b.is_ascii_alphanumeric() || b == b'[')
        && host.iter().all(|&b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':' | b'[' | b']' | b'_' | b'%')
        })
}

fn valid_host_end(bytes: &[u8], at_pos: usize, scan_end: usize) -> Option<usize> {
    let raw_host = &bytes[at_pos + 1..scan_end];
    let host_len = raw_host
        .iter()
        .position(|&b| matches!(b, b'<' | b'>' | b'{' | b'}' | b'\\'))
        .unwrap_or(raw_host.len());
    let host = &raw_host[..host_len];
    is_valid_url_host(host).then_some(at_pos + 1 + host_len)
}

fn looks_like_html_tag(rest: &[u8]) -> bool {
    if rest.len() < 3 || rest[0] != b'<' {
        return false;
    }
    let start = if rest[1] == b'/' { 2 } else { 1 };
    if start >= rest.len() || !rest[start].is_ascii_alphabetic() {
        return false;
    }
    let max_end = rest.len().min(32);
    for &b in &rest[start + 1..max_end] {
        if b == b'>' {
            return true;
        }
        if !(b.is_ascii_alphanumeric() || matches!(b, b'-' | b'/' | b'_' | b':')) {
            return false;
        }
    }
    false
}

fn is_likely_url_host(host: &[u8], delim: u8, rest: &[u8]) -> bool {
    if !is_valid_url_host(host) {
        return false;
    }
    if host.contains(&b'.')
        || host.starts_with(b"[")
        || host.eq_ignore_ascii_case(b"localhost")
        || matches!(delim, b'>' | b'}')
    {
        return true;
    }
    if let Some(colon) = host.iter().rposition(|&b| b == b':') {
        let port = &host[colon + 1..];
        if !port.is_empty() && port.iter().all(|&b| b.is_ascii_digit()) {
            return true;
        }
    }
    delim == b'<' && looks_like_html_tag(rest)
}

fn is_url_env_template(pass: &str) -> bool {
    if let Some(rest) = pass.strip_prefix("${") {
        if let Some(inner) = rest.strip_suffix('}') {
            return !inner.is_empty()
                && inner
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_');
        }
        return false;
    }
    if let Some(rest) = pass.strip_prefix('$') {
        return !rest.is_empty()
            && rest.as_bytes()[0].is_ascii_uppercase()
            && rest
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    }
    false
}

/// Only treat `<...>` as a placeholder when the inner text is a simple placeholder
/// label (e.g. `<password>`, `<YOUR_PASS>`, `<DB_PASSWORD>`), never a real secret
/// wrapped in angle brackets like `<Tr0ub4dor&3!>`.
fn is_url_angle_placeholder(pass: &str) -> bool {
    let Some(inner) = pass.strip_prefix('<').and_then(|s| s.strip_suffix('>')) else {
        return false;
    };
    if inner.is_empty()
        || !inner
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'-' || b == b' ')
    {
        return false;
    }
    let lower = inner.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "password"
            | "pass"
            | "passwd"
            | "pwd"
            | "secret"
            | "token"
            | "key"
            | "api_key"
            | "apikey"
            | "placeholder"
            | "redacted"
    ) || lower.starts_with("your_")
        || lower.starts_with("your-")
        || lower.starts_with("my_")
        || lower.ends_with("_pass")
        || lower.ends_with("_password")
        || lower.ends_with("_secret")
        || lower.ends_with("_token")
        || lower.ends_with("_key")
}

// Rule 16a: Discord webhook URL
const DISCORD_WEBHOOK_PREFIXES: &[&[u8]] = &[
    b"https://discord.com/api/webhooks/",
    b"https://discordapp.com/api/webhooks/",
    b"https://ptb.discord.com/api/webhooks/",
    b"https://canary.discord.com/api/webhooks/",
];

pub(super) fn match_discord_webhook(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if follows_word_byte(bytes, i, |b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let s = &bytes[i..limit];
    let mut pfx_len = 0usize;
    for &pfx in DISCORD_WEBHOOK_PREFIXES {
        if s.len() >= pfx.len() && s[..pfx.len()].eq_ignore_ascii_case(pfx) {
            pfx_len = pfx.len();
            break;
        }
    }
    if pfx_len == 0 {
        return None;
    }
    let id_start = i + pfx_len;
    let id_end = scan_while(bytes, id_start, limit, |b| b.is_ascii_digit());
    if id_end - id_start < 10 || id_end >= limit || bytes[id_end] != b'/' {
        return None;
    }
    let tok_start = id_end + 1;
    let tok_end = scan_while(bytes, tok_start, limit, is_token_b64url);
    if tok_end - tok_start < 20 {
        return None;
    }
    Some((
        Span {
            start: i,
            end: tok_end,
            rule: "discord_webhook",
        },
        tok_end,
    ))
}

// Rule 16b: Discord bot token ([MNO]<23..27>.<6>.<27..38> with base64 snowflake in seg1)
pub(super) fn match_discord_bot_token(
    bytes: &[u8],
    i: usize,
    limit: usize,
) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dot(bytes, i) {
        return None;
    }
    let seg1_max = limit.min(i + 30);
    let seg1_end = scan_while(bytes, i, seg1_max, is_token_b64url);
    let seg1_len = seg1_end - i;
    if !(24..=28).contains(&seg1_len) || seg1_end >= limit || bytes[seg1_end] != b'.' {
        return None;
    }
    let seg2_start = seg1_end + 1;
    let seg2_max = limit.min(seg2_start + 8);
    let seg2_end = scan_while(bytes, seg2_start, seg2_max, is_token_b64url);
    if seg2_end - seg2_start != 6 || seg2_end >= limit || bytes[seg2_end] != b'.' {
        return None;
    }
    let seg3_start = seg2_end + 1;
    let seg3_max = limit.min(seg3_start + 42);
    let seg3_end = scan_while(bytes, seg3_start, seg3_max, is_token_b64url);
    let seg3_len = seg3_end - seg3_start;
    if !(27..=38).contains(&seg3_len) {
        return None;
    }
    if seg3_end < limit && is_token_b64url(bytes[seg3_end]) {
        return None;
    }
    if !is_base64_discord_snowflake(&bytes[i..seg1_end]) {
        return None;
    }
    Some((
        Span {
            start: i,
            end: seg3_end,
            rule: "discord_bot_token",
        },
        seg3_end,
    ))
}

fn is_base64_discord_snowflake(seg: &[u8]) -> bool {
    let mut out = Vec::with_capacity(24);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for &b in seg {
        let val: u32 = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return false,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    (17..=20).contains(&out.len()) && out.iter().all(|&b| b.is_ascii_digit())
}

// Rule 17: Slack webhook URL (https://hooks.slack.com/services/T.../B.../...)
const SLACK_WEBHOOK_PREFIXES: &[&[u8]] = &[
    b"https://hooks.slack.com/services/",
    b"https://hooks.slack-gov.com/services/",
];

pub(super) fn match_slack_webhook(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if follows_word_byte(bytes, i, |b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let s = &bytes[i..limit];
    let mut pfx_len = 0usize;
    for &pfx in SLACK_WEBHOOK_PREFIXES {
        if s.len() >= pfx.len() && s[..pfx.len()].eq_ignore_ascii_case(pfx) {
            pfx_len = pfx.len();
            break;
        }
    }
    if pfx_len == 0 {
        return None;
    }
    let t_start = i + pfx_len;
    if t_start >= limit || bytes[t_start] != b'T' {
        return None;
    }
    let t_end = scan_while(bytes, t_start + 1, limit, is_token_alnum);
    if t_end - (t_start + 1) < 6 || t_end >= limit || bytes[t_end] != b'/' {
        return None;
    }
    let b_start = t_end + 1;
    if b_start >= limit || bytes[b_start] != b'B' {
        return None;
    }
    let b_end = scan_while(bytes, b_start + 1, limit, is_token_alnum);
    if b_end - (b_start + 1) < 6 || b_end >= limit || bytes[b_end] != b'/' {
        return None;
    }
    let tok_start = b_end + 1;
    let tok_end = scan_while(bytes, tok_start, limit, is_token_alnum);
    if tok_end - tok_start < 16 {
        return None;
    }
    Some((
        Span {
            start: i,
            end: tok_end,
            rule: "slack_webhook",
        },
        tok_end,
    ))
}
