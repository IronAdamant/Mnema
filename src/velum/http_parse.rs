//! Pure-std HTTP/1.1 request parser, chunked transfer decoder, and loopback host check.

use std::io::{BufRead, BufReader, Read};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_COUNT: usize = 128;
const MAX_LINE_BYTES: usize = 8 * 1024;

/// Parsed HTTP/1.1 request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// Looks up the first header matching `name` (ASCII case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Loopback host header check to block DNS-rebinding attempts.
///
/// Permits only `localhost`, `127.0.0.1`, or `[::1]` with an optional valid `:port`.
pub fn check_host_header(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed != host {
        return false;
    }

    if let Some(rest) = trimmed.strip_prefix("[::1]") {
        if rest.is_empty() {
            return true;
        }
        if let Some(port_str) = rest.strip_prefix(':') {
            return is_valid_port(port_str);
        }
        return false;
    }

    let (hostname, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };

    let host_ok = hostname.eq_ignore_ascii_case("localhost") || hostname == "127.0.0.1";
    if !host_ok {
        return false;
    }

    match port_opt {
        None => true,
        Some(p) => is_valid_port(p),
    }
}

fn is_valid_port(port_str: &str) -> bool {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    match port_str.parse::<u16>() {
        Ok(p) => p > 0,
        Err(_) => false,
    }
}

/// Reads a single LF-terminated line bounded to `max_len` bytes, stripping trailing `\r\n` or `\n`.
fn read_line_capped<R: BufRead>(reader: &mut R, max_len: usize) -> Result<Option<String>, String> {
    let mut buf = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| format!("I/O error reading HTTP line: {e}"))?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len() + nl_pos + 1 > max_len {
                return Err("HTTP header line exceeds maximum length".to_string());
            }
            buf.extend_from_slice(&available[..nl_pos]);
            reader.consume(nl_pos + 1);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            break;
        } else {
            let take = available.len();
            if buf.len() + take > max_len {
                return Err("HTTP header line exceeds maximum length".to_string());
            }
            buf.extend_from_slice(available);
            reader.consume(take);
        }
    }
    if buf.contains(&0) || buf.contains(&b'\r') {
        return Err("HTTP header contains disallowed control byte".to_string());
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| "HTTP header is not valid UTF-8".to_string())
}

/// Parses an HTTP/1.1 request from `reader` with strict header and body limits.
///
/// Supports both `Content-Length` and `Transfer-Encoding: chunked` and rejects
/// conflicting framing headers to prevent HTTP request smuggling.
pub fn parse_http_request<R: Read>(reader: &mut R, max_body: usize) -> Result<HttpRequest, String> {
    let mut br = BufReader::new(reader);

    let request_line = read_line_capped(&mut br, MAX_LINE_BYTES)?
        .ok_or_else(|| "empty HTTP request".to_string())?;
    let mut parts = request_line.split(' ');
    let method = parts
        .next()
        .filter(|m| !m.is_empty() && m.bytes().all(is_tchar))
        .ok_or_else(|| "invalid HTTP method".to_string())?
        .to_string();
    let target = parts
        .next()
        .filter(|t| !t.is_empty() && t.bytes().all(|b| (0x21..=0x7e).contains(&b)))
        .ok_or_else(|| "missing or invalid HTTP request target".to_string())?;
    let version = parts
        .next()
        .ok_or_else(|| "missing HTTP version".to_string())?;
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err("unsupported or malformed HTTP version".to_string());
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };

    let mut headers: Vec<(String, String)> = Vec::new();
    let mut header_bytes = request_line.len();
    loop {
        let line = read_line_capped(&mut br, MAX_LINE_BYTES)?
            .ok_or_else(|| "unexpected EOF while reading HTTP headers".to_string())?;
        if line.is_empty() {
            break;
        }
        header_bytes = header_bytes.saturating_add(line.len() + 2);
        if header_bytes > MAX_HEADER_BYTES {
            return Err("HTTP headers exceed maximum allowed size".to_string());
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err("too many HTTP headers".to_string());
        }
        let (name, val) = line
            .split_once(':')
            .ok_or_else(|| "malformed HTTP header line".to_string())?;
        if name.is_empty() || !name.bytes().all(is_tchar) {
            return Err("invalid HTTP header name".to_string());
        }
        if !val.bytes().all(is_header_value_byte) {
            return Err(
                "HTTP header value contains disallowed control or non-ASCII byte".to_string(),
            );
        }
        headers.push((name.to_string(), val.trim().to_string()));
    }

    // Framing validation (smuggling prevention).
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding_chunked = false;
    let mut host_count: usize = 0;
    for (k, v) in &headers {
        if k.eq_ignore_ascii_case("host") {
            host_count += 1;
            if host_count > 1 {
                return Err("duplicate Host headers".to_string());
            }
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            if v.eq_ignore_ascii_case("chunked") {
                transfer_encoding_chunked = true;
            } else {
                return Err(format!("unsupported Transfer-Encoding '{v}'"));
            }
        } else if k.eq_ignore_ascii_case("content-length") {
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err("invalid Content-Length header".to_string());
            }
            let parsed: usize = v
                .parse()
                .map_err(|_| "Content-Length overflow".to_string())?;
            match content_length {
                Some(prev) if prev != parsed => {
                    return Err("conflicting Content-Length headers".to_string());
                }
                _ => content_length = Some(parsed),
            }
        }
    }

    if transfer_encoding_chunked && content_length.is_some() {
        return Err("conflicting Transfer-Encoding and Content-Length headers".to_string());
    }

    let body = if transfer_encoding_chunked {
        read_chunked_body(&mut br, max_body)?
    } else if let Some(len) = content_length {
        if len > max_body {
            return Err(format!(
                "PAYLOAD_TOO_LARGE: Content-Length {len} exceeds limit {max_body}"
            ));
        }
        let mut out = Vec::with_capacity(len.min(64 * 1024));
        let mut limited = br.take(len as u64);
        limited
            .read_to_end(&mut out)
            .map_err(|e| format!("failed reading HTTP body: {e}"))?;
        if out.len() != len {
            return Err("truncated HTTP request body".to_string());
        }
        out
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_body: usize) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    loop {
        let size_line = read_line_capped(reader, MAX_LINE_BYTES)?
            .ok_or_else(|| "unexpected EOF in chunked body".to_string())?;
        let hex_part = match size_line.split_once(';') {
            Some((h, _)) => h.trim(),
            None => size_line.trim(),
        };
        if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid chunk size".to_string());
        }
        let chunk_len =
            usize::from_str_radix(hex_part, 16).map_err(|_| "chunk size overflow".to_string())?;

        if chunk_len == 0 {
            // Consume optional trailer lines until empty line.
            let mut trailer_count = 0usize;
            loop {
                let trailer = read_line_capped(reader, MAX_LINE_BYTES)?;
                match trailer {
                    None => break,
                    Some(t) if t.is_empty() => break,
                    Some(_) => {
                        trailer_count += 1;
                        if trailer_count > MAX_HEADER_COUNT {
                            return Err("too many chunked trailers".to_string());
                        }
                    }
                }
            }
            break;
        }

        let new_len = body
            .len()
            .checked_add(chunk_len)
            .ok_or_else(|| "PAYLOAD_TOO_LARGE: chunked body overflow".to_string())?;
        if new_len > max_body {
            return Err(format!(
                "PAYLOAD_TOO_LARGE: chunked body exceeds limit {max_body}"
            ));
        }

        let mut remaining = chunk_len;
        let mut scratch = [0u8; 8192];
        while remaining > 0 {
            let want = remaining.min(scratch.len());
            reader
                .read_exact(&mut scratch[..want])
                .map_err(|e| format!("truncated chunk data: {e}"))?;
            body.extend_from_slice(&scratch[..want]);
            remaining -= want;
        }

        // Consume mandatory trailing CRLF (or LF) after chunk data.
        let mut crlf = [0u8; 1];
        reader
            .read_exact(&mut crlf)
            .map_err(|_| "missing chunk terminator".to_string())?;
        if crlf[0] == b'\r' {
            reader
                .read_exact(&mut crlf)
                .map_err(|_| "incomplete CRLF chunk terminator".to_string())?;
            if crlf[0] != b'\n' {
                return Err("malformed CRLF chunk terminator".to_string());
            }
        } else if crlf[0] != b'\n' {
            return Err("malformed chunk terminator".to_string());
        }
    }
    Ok(body)
}

fn is_header_value_byte(b: u8) -> bool {
    b == b'\t' || (0x20..=0x7e).contains(&b)
}

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_guard_checks_loopback_only() {
        assert!(check_host_header("localhost"));
        assert!(check_host_header("LOCALHOST:8080"));
        assert!(check_host_header("127.0.0.1"));
        assert!(check_host_header("127.0.0.1:9000"));
        assert!(check_host_header("[::1]"));
        assert!(check_host_header("[::1]:3000"));

        assert!(!check_host_header(""));
        assert!(!check_host_header("evil.com"));
        assert!(!check_host_header("localhost.evil.com"));
        assert!(!check_host_header("127.0.0.1:0"));
        assert!(!check_host_header("127.0.0.1:abc"));
        assert!(!check_host_header("[::1]:99999"));
        assert!(!check_host_header("0.0.0.0:8080"));
    }

    #[test]
    fn parse_chunked_and_reject_smuggling() {
        let raw = b"POST /upload?a=1 HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut cursor = &raw[..];
        let req = parse_http_request(&mut cursor, 1024).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/upload");
        assert_eq!(req.query, "a=1");
        assert_eq!(req.body, b"hello world");

        let smuggle = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let mut cursor2 = &smuggle[..];
        assert!(parse_http_request(&mut cursor2, 1024).is_err());
    }
}
