//! SSRF protection: URL validation, IP/CIDR blocking (including IPv4-mapped and
//! RFC 6052 / RFC 8215 NAT64 IPv6 unwrapping), metadata hostname blocking, and
//! single-resolution IP pinning.

use std::error::Error;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};

/// A validated and DNS-pinned HTTP/HTTPS target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path_and_query: String,
    pub addr: SocketAddr,
}

impl ResolvedTarget {
    /// Formats a `host:port:ip` argument suitable for `curl --resolve`,
    /// bracketing IPv6 literal hosts and IPv6 target addresses.
    pub fn curl_resolve_arg(&self) -> String {
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        let ip = match self.addr.ip() {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        format!("{host}:{}:{ip}", self.port)
    }
}

/// Error returned when a URL or resolved IP fails SSRF validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsrfError {
    pub message: String,
}

impl SsrfError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for SsrfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for SsrfError {}

/// Returns `true` if `ip` belongs to a non-public, internal, link-local,
/// metadata, multicast, reserved, documentation, or NAT64-wrapped blocked range.
pub fn is_blocked_ip(ip: IpAddr, allow_loopback: bool) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4, allow_loopback),
        IpAddr::V6(v6) => is_blocked_ipv6(v6, allow_loopback),
    }
}

fn is_blocked_ipv4(v4: Ipv4Addr, allow_loopback: bool) -> bool {
    let [a, b, c, _d] = v4.octets();

    // 0.0.0.0/8 (unspecified / "this host on this network")
    if a == 0 {
        return true;
    }
    // 127.0.0.0/8 (loopback)
    if a == 127 {
        return !allow_loopback;
    }
    // 10.0.0.0/8 (RFC 1918 private)
    if a == 10 {
        return true;
    }
    // 172.16.0.0/12 (RFC 1918 private)
    if a == 172 && (16..=31).contains(&b) {
        return true;
    }
    // 192.168.0.0/16 (RFC 1918 private)
    if a == 192 && b == 168 {
        return true;
    }
    // 100.64.0.0/10 (RFC 6598 Shared Address Space / CGNAT)
    if a == 100 && (64..=127).contains(&b) {
        return true;
    }
    // 169.254.0.0/16 (link-local & cloud metadata 169.254.169.254)
    if a == 169 && b == 254 {
        return true;
    }
    // 192.0.0.0/24 (IETF protocol assignments)
    if a == 192 && b == 0 && c == 0 {
        return true;
    }
    // 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24 (RFC 5737 documentation)
    if (a == 192 && b == 0 && c == 2)
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
    {
        return true;
    }
    // 198.18.0.0/15 (RFC 2544 benchmarking)
    if a == 198 && (b == 18 || b == 19) {
        return true;
    }
    // 224.0.0.0/4 (multicast) and 240.0.0.0/4 (reserved & broadcast 255.255.255.255)
    if a >= 224 {
        return true;
    }

    false
}

fn ipv4_from_two_segments(hi: u16, lo: u16) -> Ipv4Addr {
    Ipv4Addr::new(
        (hi >> 8) as u8,
        (hi & 0xff) as u8,
        (lo >> 8) as u8,
        (lo & 0xff) as u8,
    )
}

fn is_blocked_ipv6(v6: Ipv6Addr, allow_loopback: bool) -> bool {
    // :: (unspecified)
    if v6.is_unspecified() {
        return true;
    }
    // ::1 (loopback)
    if v6.is_loopback() {
        return !allow_loopback;
    }

    let [s0, s1, s2, s3, s4, s5, s6, s7] = v6.segments();

    // ::ffff:0:0/96 (IPv4-mapped IPv6)
    if let Some(v4) = v6.to_ipv4_mapped() {
        return is_blocked_ipv4(v4, allow_loopback);
    }

    // ::ffff:0:0:0/96 (RFC 2765 IPv4-translated)
    if s0 == 0 && s1 == 0 && s2 == 0 && s3 == 0 && s4 == 0xffff && s5 == 0 {
        let v4 = ipv4_from_two_segments(s6, s7);
        return is_blocked_ipv4(v4, allow_loopback);
    }

    // ::/96 (deprecated IPv4-compatible IPv6, excluding :: and ::1 handled above)
    if s0 == 0 && s1 == 0 && s2 == 0 && s3 == 0 && s4 == 0 && s5 == 0 {
        let v4 = ipv4_from_two_segments(s6, s7);
        return is_blocked_ipv4(v4, allow_loopback);
    }

    // RFC 6052 Well-Known NAT64 prefix: 64:ff9b::/96
    if s0 == 0x0064 && s1 == 0xff9b && s2 == 0 && s3 == 0 && s4 == 0 && s5 == 0 {
        let v4 = ipv4_from_two_segments(s6, s7);
        return is_blocked_ipv4(v4, allow_loopback);
    }

    // RFC 8215 Local-Use NAT64 prefix: 64:ff9b:1::/48 is blocked unconditionally.
    if s0 == 0x0064 && s1 == 0xff9b && s2 == 0x0001 {
        return true;
    }

    // 2002::/16 (6to4 embedding IPv4 in segments 1..=2)
    if s0 == 0x2002 {
        let v4 = ipv4_from_two_segments(s1, s2);
        return is_blocked_ipv4(v4, allow_loopback);
    }

    // fc00::/7 (Unique Local Address)
    if (s0 & 0xfe00) == 0xfc00 {
        return true;
    }

    // fe80::/10 (Link-Local) and fec0::/10 (deprecated Site-Local)
    if (s0 & 0xffc0) == 0xfe80 || (s0 & 0xffc0) == 0xfec0 {
        return true;
    }

    // ff00::/8 (Multicast)
    if (s0 & 0xff00) == 0xff00 {
        return true;
    }

    // 2001:db8::/32 (RFC 3849 Documentation)
    if s0 == 0x2001 && s1 == 0x0db8 {
        return true;
    }

    false
}

/// Returns `true` if `host` is a blocked cloud-metadata, internal, or loopback hostname.
pub fn is_blocked_hostname(host: &str, allow_loopback: bool) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() || !trimmed.is_ascii() {
        return true;
    }
    if trimmed
        .bytes()
        .any(|b| b <= 0x20 || b == 0x7f || b == b'@' || b == b'/' || b == b'\\' || b == b'%')
    {
        return true;
    }

    // Strip trailing FQDN dots first, then unwrap optional IPv6 brackets.
    let no_dots = trimmed.trim_end_matches('.');
    let unwrapped = if no_dots.starts_with('[') && no_dots.ends_with(']') && no_dots.len() >= 2 {
        &no_dots[1..no_dots.len() - 1]
    } else {
        no_dots
    };
    let normalized = unwrapped.trim_end_matches('.').to_ascii_lowercase();
    if normalized.is_empty() {
        return true;
    }

    // Direct IP literal check (standard IPv4/IPv6 plus BSD non-dotted decimal/octal/hex IPv4).
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        return is_blocked_ip(ip, allow_loopback);
    }
    if let Some(v4) = parse_non_dotted_ipv4(&normalized) {
        return is_blocked_ip(IpAddr::V4(v4), allow_loopback);
    }

    // Loopback aliases.
    if normalized == "localhost"
        || normalized.ends_with(".localhost")
        || normalized == "localhost.localdomain"
        || normalized.ends_with(".localhost.localdomain")
        || normalized == "ip6-localhost"
        || normalized == "ip6-loopback"
    {
        return !allow_loopback;
    }

    // Cloud metadata & internal hostname aliases.
    if normalized == "metadata.google.internal"
        || normalized == "metadata.goog"
        || normalized.ends_with(".metadata.goog")
        || normalized == "metadata"
        || normalized == "instance-data"
        || normalized.ends_with(".instance-data")
        || normalized == "internal"
        || normalized.ends_with(".internal")
    {
        return true;
    }

    false
}

fn parse_ipv4_part(part: &str) -> Option<u32> {
    if part.is_empty() {
        return None;
    }
    if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
        if hex.is_empty() {
            return None;
        }
        return u32::from_str_radix(hex, 16).ok();
    }
    if part.len() > 1 && part.starts_with('0') {
        return u32::from_str_radix(part, 8).ok();
    }
    part.parse::<u32>().ok()
}

/// Parses BSD `inet_aton` IPv4 forms (`2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`).
fn parse_non_dotted_ipv4(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut vals = [0u32; 4];
    for (idx, part) in parts.iter().enumerate() {
        vals[idx] = parse_ipv4_part(part)?;
    }
    let ip_u32 = match parts.len() {
        1 => vals[0],
        2 => {
            if vals[0] > 0xff || vals[1] > 0x00ff_ffff {
                return None;
            }
            (vals[0] << 24) | vals[1]
        }
        3 => {
            if vals[0] > 0xff || vals[1] > 0xff || vals[2] > 0xffff {
                return None;
            }
            (vals[0] << 24) | (vals[1] << 16) | vals[2]
        }
        4 => {
            if vals.iter().any(|&v| v > 0xff) {
                return None;
            }
            (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]
        }
        _ => return None,
    };
    Some(Ipv4Addr::from(ip_u32))
}

/// Validates HTTP/HTTPS URL syntax and returns `(scheme, host, port, path_and_query)`.
///
/// Rejects non-HTTP(S) schemes, embedded credentials (`user:pass@`), ASCII control
/// characters, whitespace, backslashes in authority, and invalid IPv6 literals.
pub fn validate_url_syntax(url: &str) -> Result<(String, String, u16, String), SsrfError> {
    if url.is_empty() {
        return Err(SsrfError::new("URL is empty"));
    }
    for ch in url.chars() {
        if ch.is_ascii_control() || ch.is_whitespace() {
            return Err(SsrfError::new(
                "URL contains disallowed control character or whitespace",
            ));
        }
    }

    let (raw_scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| SsrfError::new("URL missing scheme delimiter '://'"))?;
    let scheme = raw_scheme.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "http" => 80u16,
        "https" => 443u16,
        _ => {
            return Err(SsrfError::new(format!(
                "unsupported URL scheme '{raw_scheme}'; only http and https are allowed"
            )));
        }
    };

    // Strip URL fragment (#...) before splitting authority and path/query.
    let before_fragment = match rest.find('#') {
        Some(idx) => &rest[..idx],
        None => rest,
    };

    let authority_end = before_fragment
        .find(['/', '?'])
        .unwrap_or(before_fragment.len());
    let authority = &before_fragment[..authority_end];
    let remainder = &before_fragment[authority_end..];

    if authority.is_empty() {
        return Err(SsrfError::new("URL missing host authority"));
    }
    if authority.contains('@') {
        return Err(SsrfError::new("URL credentials are not permitted"));
    }
    if authority.contains('\\') {
        return Err(SsrfError::new(
            "URL authority contains disallowed backslash",
        ));
    }

    let (host, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let close_idx = after_open
            .find(']')
            .ok_or_else(|| SsrfError::new("unclosed IPv6 bracket in URL host"))?;
        let ipv6_str = &after_open[..close_idx];
        if ipv6_str.contains('%') {
            return Err(SsrfError::new("IPv6 zone identifiers are not permitted"));
        }
        if ipv6_str.parse::<Ipv6Addr>().is_err() {
            return Err(SsrfError::new("invalid IPv6 literal in URL host"));
        }
        let after_close = &after_open[close_idx + 1..];
        let port = if after_close.is_empty() {
            default_port
        } else if let Some(port_str) = after_close.strip_prefix(':') {
            parse_port(port_str)?
        } else {
            return Err(SsrfError::new("unexpected characters after IPv6 literal"));
        };
        (ipv6_str.to_ascii_lowercase(), port)
    } else if let Some((h, port_str)) = authority.split_once(':') {
        if port_str.contains(':') {
            return Err(SsrfError::new(
                "invalid authority: multiple colons outside IPv6 brackets",
            ));
        }
        let port = parse_port(port_str)?;
        (validate_host_chars(h)?, port)
    } else {
        (validate_host_chars(authority)?, default_port)
    };

    let path_and_query = if remainder.is_empty() {
        "/".to_string()
    } else if remainder.starts_with('?') {
        format!("/{remainder}")
    } else {
        remainder.to_string()
    };

    Ok((scheme, host, port, path_and_query))
}

fn parse_port(port_str: &str) -> Result<u16, SsrfError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SsrfError::new("invalid port number in URL"));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| SsrfError::new("port number out of range"))?;
    if port == 0 {
        return Err(SsrfError::new("port 0 is not permitted"));
    }
    Ok(port)
}

fn validate_host_chars(raw: &str) -> Result<String, SsrfError> {
    if raw.is_empty() {
        return Err(SsrfError::new("URL host is empty"));
    }
    if !raw.is_ascii() {
        return Err(SsrfError::new(
            "URL host must contain only ASCII characters",
        ));
    }
    if raw
        .bytes()
        .any(|b| b == b'[' || b == b']' || b == b'%' || b <= 0x20 || b == 0x7f)
    {
        return Err(SsrfError::new("URL host contains invalid characters"));
    }
    Ok(raw.to_ascii_lowercase())
}

/// Validates a URL, resolves its host once via `ToSocketAddrs`, verifies EVERY
/// returned IP against [`is_blocked_ip`], and pins the first valid [`SocketAddr`].
pub fn validate_and_resolve(url: &str, allow_loopback: bool) -> Result<ResolvedTarget, SsrfError> {
    let (scheme, host, port, path_and_query) = validate_url_syntax(url)?;

    if is_blocked_hostname(&host, allow_loopback) {
        return Err(SsrfError::new(format!("blocked host '{host}'")));
    }

    let addrs: Vec<SocketAddr> = if let Ok(ip) = host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, port)]
    } else {
        (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|e| SsrfError::new(format!("DNS resolution failed for '{host}': {e}")))?
            .collect()
    };

    if addrs.is_empty() {
        return Err(SsrfError::new(format!(
            "DNS resolution returned no addresses for '{host}'"
        )));
    }

    for addr in &addrs {
        if is_blocked_ip(addr.ip(), allow_loopback) {
            return Err(SsrfError::new(format!(
                "resolved IP '{}' for host '{host}' is blocked",
                addr.ip()
            )));
        }
    }

    Ok(ResolvedTarget {
        scheme,
        host,
        port,
        path_and_query,
        addr: addrs[0],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_ipv4_private_metadata_and_reserved() {
        let always_blocked = [
            "0.0.0.0",
            "0.10.20.30",
            "10.0.0.1",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.0.1",
            "100.64.0.1",
            "100.127.255.254",
            "169.254.169.254",
            "192.0.2.1",
            "198.18.0.1",
            "198.19.0.1",
            "198.51.100.1",
            "203.0.113.1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
        ];
        for s in always_blocked {
            let ip: IpAddr = s.parse().unwrap();
            assert!(is_blocked_ip(ip, false), "{s} should be blocked");
            assert!(
                is_blocked_ip(ip, true),
                "{s} should be blocked even w/ loopback"
            );
        }

        let loopback: IpAddr = "127.0.0.1".parse().unwrap();
        assert!(is_blocked_ip(loopback, false));
        assert!(!is_blocked_ip(loopback, true));

        let public: IpAddr = "93.184.216.34".parse().unwrap();
        assert!(!is_blocked_ip(public, false));
    }

    #[test]
    fn blocks_ipv6_mapped_and_nat64() {
        let cases = [
            ("::", true, true),
            ("::1", true, false),
            ("fc00::1", true, true),
            ("fe80::1", true, true),
            ("ff02::1", true, true),
            ("::ffff:169.254.169.254", true, true),
            ("::ffff:127.0.0.1", true, false),
            ("::ffff:93.184.216.34", false, false),
            ("64:ff9b::169.254.169.254", true, true),
            ("64:ff9b::10.0.0.1", true, true),
            ("64:ff9b::127.0.0.1", true, false),
            ("64:ff9b::93.184.216.34", false, false),
            ("64:ff9b:1::169.254.169.254", true, true),
            ("64:ff9b:1::192.168.1.1", true, true),
            ("64:ff9b:1:a9fe:a9:fe00:800:1", true, true),
            ("64:ff9b:1::93.184.216.34", true, true),
            ("2606:4700:4700::1111", false, false),
        ];
        for (addr, exp_no_lb, exp_lb) in cases {
            let ip: IpAddr = addr.parse().unwrap();
            assert_eq!(is_blocked_ip(ip, false), exp_no_lb, "addr={addr} lb=false");
            assert_eq!(is_blocked_ip(ip, true), exp_lb, "addr={addr} lb=true");
        }
    }

    #[test]
    fn url_syntax_rejects_smuggling_and_credentials() {
        assert!(validate_url_syntax("file:///etc/passwd").is_err());
        assert!(validate_url_syntax("http://user:pass@example.com/").is_err());
        assert!(validate_url_syntax("http://example.com/\r\nX: y").is_err());
        assert!(validate_url_syntax("http://example.com/ a").is_err());
        assert!(validate_url_syntax("http://evil.com\\@169.254.169.254").is_err());
        assert!(validate_url_syntax("https://b\u{00fc}cher-pin.test/").is_err());
        assert!(validate_and_resolve("https://b\u{00fc}cher-pin.test/", false).is_err());
        assert!(is_blocked_hostname("b\u{00fc}cher-pin.test", true));
        // Non-dotted IPv4 literals (decimal, octal, hex, short form).
        for lb in ["2130706433", "0177.0.0.1", "0x7f000001", "127.1"] {
            assert!(is_blocked_hostname(lb, false), "{lb} must block");
            assert!(!is_blocked_hostname(lb, true), "{lb} allowed w/ loopback");
        }
        for priv_ip in ["0xa9fea9fe", "2852039166", "10.1", "167772161"] {
            assert!(is_blocked_hostname(priv_ip, true), "{priv_ip} must block");
        }
        assert!(is_blocked_hostname("[::1].", false));
        assert!(is_blocked_hostname("foo.localhost.localdomain", false));
        assert!(!is_blocked_hostname("1572395042", false)); // 93.184.216.34
        let ok = validate_url_syntax("https://Example.COM:8443/v1?a=1#frag").unwrap();
        assert_eq!(
            ok,
            (
                "https".to_string(),
                "example.com".to_string(),
                8443,
                "/v1?a=1".to_string()
            )
        );
    }

    #[test]
    fn resolve_loopback_and_curl_pin() {
        assert!(validate_and_resolve("http://127.0.0.1:8080/health", false).is_err());
        let target = validate_and_resolve("http://127.0.0.1:8080/health?x=1", true).unwrap();
        assert_eq!(target.curl_resolve_arg(), "127.0.0.1:8080:127.0.0.1");
        assert_eq!(target.path_and_query, "/health?x=1");

        let v6_target = validate_and_resolve("http://[::1]:8080/health", true).unwrap();
        assert_eq!(v6_target.curl_resolve_arg(), "[::1]:8080:[::1]");

        let v6_named = ResolvedTarget {
            scheme: "http".to_string(),
            host: "localhost".to_string(),
            port: 8080,
            path_and_query: "/".to_string(),
            addr: SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8080),
        };
        assert_eq!(v6_named.curl_resolve_arg(), "localhost:8080:[::1]");
    }
}
