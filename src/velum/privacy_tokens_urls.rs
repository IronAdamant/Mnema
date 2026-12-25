//! Pass 2 URL credential, webhook, and Discord bot token matchers.

use super::privacy::{tick, Span};
use super::privacy_placeholders::{is_env_var_name, is_exact_redacted_sentinel};
use super::privacy_tokens_helpers::{
    follows_word_byte, is_left_boundary_no_dot, is_repeated_char, is_token_alnum, is_token_b64url,
    scan_while,
};

fn match_any_prefix(s: &[u8], prefixes: &[&[u8]]) -> usize {
    for &p in prefixes {
        if s.len() >= p.len() && s[..p.len()].eq_ignore_ascii_case(p) {
            return p.len();
        }
    }
    0
}

// Rule 15: URL/DB embedded credentials (scheme://user:pass@host)
fn match_url_scheme_len(s: &[u8]) -> usize {
    if s.len() < 5 {
        return 0;
    }
    let list: &[&[u8]] = match s[0].to_ascii_lowercase() {
        b'h' => &[b"https://", b"http://"],
        b'p' => &[b"postgresql://", b"postgres://"],
        b'm' => &[b"mongodb+srv://", b"mongodb://", b"mysql://"],
        b'r' => &[b"rediss://", b"redis://"],
        b'a' => &[b"amqps://", b"amqp://"],
        b'f' => &[b"ftps://", b"ftp://"],
        b's' => &[b"smtps://", b"sftp://", b"smtp://"],
        b'w' => &[b"wss://", b"ws://"],
        b'l' => &[b"ldaps://", b"ldap://"],
        _ => return 0,
    };
    match_any_prefix(s, list)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_escaped_code_unit(bytes: &[u8], k: usize, limit: usize) -> Option<(u16, usize)> {
    if k + 4 <= limit && bytes[k] == b'\\' && matches!(bytes[k + 1], b'x' | b'X') {
        let val =
            (u16::from(hex_nibble(bytes[k + 2])?) << 4) | u16::from(hex_nibble(bytes[k + 3])?);
        return Some((val, 4));
    }
    if k + 6 <= limit && bytes[k] == b'\\' && bytes[k + 1] == b'u' {
        let mut val = 0u16;
        for &b in &bytes[k + 2..k + 6] {
            val = (val << 4) | u16::from(hex_nibble(b)?);
        }
        return Some((val, 6));
    }
    None
}

fn find_userinfo_colon(userinfo: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0usize;
    while i < userinfo.len() {
        if userinfo[i] == b':' {
            return Some((i, i + 1));
        }
        if userinfo[i] == b'\\' {
            if let Some((0x003a, esc_len)) = parse_escaped_code_unit(userinfo, i, userinfo.len()) {
                return Some((i, i + esc_len));
            }
            if i + 1 < userinfo.len() && userinfo[i + 1] == b':' {
                return Some((i, i + 2));
            }
        }
        i += 1;
    }
    None
}

fn record_at(
    bytes: &[u8],
    at_start: usize,
    host_start: usize,
    last_at: &mut Option<(usize, usize)>,
    best_at: &mut Option<(usize, usize)>,
) {
    if let Some((prev_at, prev_host)) = *last_at {
        if let Some(host_end) = valid_host_end(bytes, prev_host, at_start) {
            *best_at = Some((prev_at, host_end));
        }
    }
    *last_at = Some((at_start, host_start));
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
    let mut last_at: Option<(usize, usize)> = None;
    let mut best_at: Option<(usize, usize)> = None;
    let mut saw_colon = false;

    // Scan authority only (never crosses `/`, `?`, `#`, whitespace, unescaped quotes, parens,
    // or newline/tab escapes). Permits JSON/hex escapes (`\\`, `\"`, `\/`, `\uXXXX`, `\xHH`),
    // shell-escaped punctuation (`\!`, `\$`), and `<`, `>`, `{`, `}` inside the password;
    // treats `\u003a`/`\x3a`/`\:` as `:` and `\u0040`/`\x40`/`\@` as `@`.
    while k < limit {
        let b = bytes[k];
        if b == b'\\' {
            if let Some((code, esc_len)) = parse_escaped_code_unit(bytes, k, limit) {
                if code <= 0x0020 || code == 0x007f {
                    break;
                }
                if code == 0x003a {
                    saw_colon = true;
                    k += esc_len;
                    continue;
                }
                if code == 0x0040 {
                    record_at(bytes, k, k + esc_len, &mut last_at, &mut best_at);
                    k += esc_len;
                    continue;
                }
                let ends_auth = matches!(code, 0x002f | 0x003f | 0x0023 | 0x0022 | 0x0027 | 0x0060);
                if !saw_colon && ends_auth {
                    break;
                }
                if let Some((_, host_start)) = last_at {
                    let host = &bytes[host_start..k];
                    if (ends_auth && is_valid_url_host(host))
                        || is_likely_url_host(host, b'\\', &bytes[k..limit])
                    {
                        break;
                    }
                }
                k += esc_len;
                continue;
            }
            if last_at.is_some_and(|(_, hs)| is_valid_url_host(&bytes[hs..k])) {
                break;
            }
            if k + 1 < limit {
                let next = bytes[k + 1];
                if next == b':' {
                    saw_colon = true;
                    k += 2;
                    continue;
                }
                if next == b'@' {
                    record_at(bytes, k, k + 2, &mut last_at, &mut best_at);
                    k += 2;
                    continue;
                }
                if matches!(next, b'\\' | b'"' | b'/') || (saw_colon && next.is_ascii_punctuation())
                {
                    k += 2;
                    continue;
                }
            }
            break;
        }
        if matches!(b, b'<' | b'>' | b'{' | b'}' | b'(' | b')' | b',' | b';') {
            if !saw_colon
                || last_at
                    .is_some_and(|(_, hs)| is_likely_url_host(&bytes[hs..k], b, &bytes[k..limit]))
            {
                break;
            }
            k += 1;
            continue;
        }
        if matches!(b, b'/' | b'?' | b'#' | b'"' | b'\'' | b'`') || b.is_ascii_whitespace() {
            break;
        }
        if b == b':' {
            saw_colon = true;
        } else if b == b'@' {
            record_at(bytes, k, k + 1, &mut last_at, &mut best_at);
        }
        k += 1;
    }
    let scan_end = k;
    tick(scan_end - auth_start);
    let (at_pos, auth_end) = last_at
        .and_then(|(at, host_start)| valid_host_end(bytes, host_start, scan_end).map(|e| (at, e)))
        .or(best_at)?;

    // Require `user:pass` before `@` (first `:`, `\u003a`, `\x3a`, or `\:` separates user and pass).
    let userinfo = &bytes[auth_start..at_pos];
    let (colon_rel, pass_rel) = find_userinfo_colon(userinfo)?;
    let user = &userinfo[..colon_rel];
    let pass = &userinfo[pass_rel..];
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

fn valid_host_end(bytes: &[u8], host_start: usize, scan_end: usize) -> Option<usize> {
    let raw_host = &bytes[host_start..scan_end];
    let host_len = raw_host
        .iter()
        .position(|&b| {
            matches!(
                b,
                b'<' | b'>' | b'{' | b'}' | b'\\' | b'(' | b')' | b',' | b';'
            )
        })
        .unwrap_or(raw_host.len());
    let host = &raw_host[..host_len];
    is_valid_url_host(host).then_some(host_start + host_len)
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

fn looks_like_dotted_host(host: &[u8]) -> bool {
    let Some(dot) = host.iter().rposition(|&b| b == b'.') else {
        return false;
    };
    let tail = &host[dot + 1..];
    let tld = match tail.iter().position(|&b| b == b':') {
        Some(c) => &tail[..c],
        None => tail,
    };
    if tld.len() >= 2 && tld.iter().all(|b| b.is_ascii_alphabetic()) {
        return true;
    }
    let no_port = match host.iter().position(|&b| b == b':') {
        Some(c) => &host[..c],
        None => host,
    };
    no_port.split(|&b| b == b'.').count() == 4
        && no_port
            .split(|&b| b == b'.')
            .all(|o| !o.is_empty() && o.iter().all(|b| b.is_ascii_digit()))
}

fn is_likely_url_host(host: &[u8], delim: u8, rest: &[u8]) -> bool {
    if !is_valid_url_host(host) {
        return false;
    }
    if looks_like_dotted_host(host)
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
    if let Some(inner) = pass.strip_prefix("${").and_then(|r| r.strip_suffix('}')) {
        return is_env_var_name(inner);
    }
    if let Some(rest) = pass.strip_prefix('$') {
        return !rest.is_empty()
            && rest.as_bytes()[0].is_ascii_uppercase()
            && is_env_var_name(rest);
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
