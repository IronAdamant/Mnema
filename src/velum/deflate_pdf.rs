//! Pure-std PDF text extractor (`FlateDecode` streams and `Tj`/`TJ`/`'`/`"` text operators).

use super::deflate::{
    inflate_raw, inflate_zlib, DeflateError, MAX_ZIP_RATIO, MAX_ZIP_RAW_BYTES,
    MAX_ZIP_UNCOMPRESSED_BYTES,
};

/// Extract text safely from a PDF document.
///
/// Scans `stream`..`endstream` blocks, inflates `/FlateDecode` streams under strict size
/// and ratio limits, and extracts text from PDF `Tj`, `TJ`, `'`, and `"` operators.
pub fn extract_pdf_text(pdf: &[u8]) -> Result<String, DeflateError> {
    if pdf.len() > MAX_ZIP_RAW_BYTES {
        return Err(DeflateError::new(format!(
            "PDF size {} exceeds {} byte limit",
            pdf.len(),
            MAX_ZIP_RAW_BYTES
        )));
    }
    let header_window = &pdf[..pdf.len().min(1024)];
    if find_subslice(header_window, b"%PDF-").is_none() {
        return Err(DeflateError::new(
            "input is not a valid PDF (%PDF- header missing)",
        ));
    }

    let mut extracted = String::new();
    let mut pos = 0usize;
    let mut total_inflated: usize = 0;

    while let Some(rel) = find_subslice(&pdf[pos..], b"stream") {
        let kw_pos = pos + rel;
        // Ensure `stream` is not part of `endstream` or another identifier.
        if kw_pos > 0 && pdf[kw_pos - 1].is_ascii_alphanumeric() {
            pos = kw_pos + 6;
            continue;
        }
        let after_kw = kw_pos + 6;
        // PDF spec: `stream` must be followed by \r\n or \n.
        let data_start =
            if pdf.get(after_kw) == Some(&b'\r') && pdf.get(after_kw + 1) == Some(&b'\n') {
                after_kw + 2
            } else if pdf.get(after_kw) == Some(&b'\n') {
                after_kw + 1
            } else {
                pos = after_kw;
                continue;
            };

        let Some(end_rel) = find_subslice(&pdf[data_start..], b"endstream") else {
            break;
        };
        let mut data_end = data_start + end_rel;
        // Trim single optional EOL immediately preceding `endstream`.
        if data_end > data_start && pdf[data_end - 1] == b'\n' {
            data_end -= 1;
            if data_end > data_start && pdf[data_end - 1] == b'\r' {
                data_end -= 1;
            }
        } else if data_end > data_start && pdf[data_end - 1] == b'\r' {
            data_end -= 1;
        }

        // Inspect preceding dictionary (up to 4 KiB back) for stream filters / subtype.
        let dict_start = kw_pos.saturating_sub(4096);
        let dict_slice = &pdf[dict_start..kw_pos];
        let dict_region = find_last_subslice(dict_slice, b"<<")
            .map(|o| &dict_slice[o..])
            .unwrap_or(dict_slice);

        let is_image = find_subslice(dict_region, b"/Subtype /Image").is_some()
            || find_subslice(dict_region, b"/Subtype/Image").is_some()
            || find_subslice(dict_region, b"/DCTDecode").is_some()
            || find_subslice(dict_region, b"/JPXDecode").is_some();

        if !is_image && data_end > data_start {
            let raw_stream = &pdf[data_start..data_end];
            let is_flate = find_subslice(dict_region, b"/FlateDecode").is_some()
                || find_subslice(dict_region, b"/Fl ").is_some()
                || find_subslice(dict_region, b"/Fl]").is_some()
                || find_subslice(dict_region, b"/Fl/").is_some();

            if is_flate {
                let remaining = MAX_ZIP_UNCOMPRESSED_BYTES.saturating_sub(total_inflated);
                let ratio_cap = raw_stream.len().saturating_mul(MAX_ZIP_RATIO).max(4096);
                let cap = remaining.min(ratio_cap);
                let inflated = match inflate_zlib(raw_stream, cap) {
                    Ok(decoded) => Ok(decoded),
                    Err(e) if e.message.contains("max_out") => return Err(e),
                    Err(_) => inflate_raw(raw_stream, cap),
                };
                match inflated {
                    Ok(decoded) => {
                        total_inflated = total_inflated.saturating_add(decoded.len());
                        if total_inflated > MAX_ZIP_UNCOMPRESSED_BYTES {
                            return Err(DeflateError::new(
                                "PDF inflated streams exceed 512 MiB limit",
                            ));
                        }
                        extract_pdf_content_ops(&decoded, &mut extracted);
                    }
                    Err(e) if e.message.contains("max_out") => return Err(e),
                    Err(_) => {
                        // Skip unreadable non-content FlateDecode streams (e.g., XRef/font subsets)
                    }
                }
            } else if find_subslice(dict_region, b"/Filter").is_none() {
                extract_pdf_content_ops(raw_stream, &mut extracted);
            }
        }

        pos = data_start + end_rel + 9;
    }

    Ok(extracted.trim().to_string())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn find_last_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

#[derive(Debug, Clone)]
enum PdfToken {
    Str(String),
    Array(Vec<PdfArrayElem>),
    Number(f64),
    Other,
}

#[derive(Debug, Clone)]
enum PdfArrayElem {
    Str(String),
    Kern(f64),
}

fn extract_pdf_content_ops(stream: &[u8], out: &mut String) {
    let mut pos = 0usize;
    let len = stream.len();
    let mut operands: Vec<PdfToken> = Vec::new();

    while pos < len {
        // Skip PDF whitespace and comments (% ... \n)
        while pos < len {
            let b = stream[pos];
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00) {
                pos += 1;
            } else if b == b'%' {
                while pos < len && stream[pos] != b'\n' && stream[pos] != b'\r' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        if pos >= len {
            break;
        }

        match stream[pos] {
            b'(' => {
                let (s, next) = parse_pdf_literal_string(stream, pos);
                pos = next;
                operands.push(PdfToken::Str(s));
            }
            b'<' if stream.get(pos + 1) == Some(&b'<') => {
                pos = skip_pdf_dict(stream, pos);
                operands.push(PdfToken::Other);
            }
            b'<' => {
                let (s, next) = parse_pdf_hex_string(stream, pos);
                pos = next;
                operands.push(PdfToken::Str(s));
            }
            b'[' => {
                let (arr, next) = parse_pdf_array(stream, pos);
                pos = next;
                operands.push(PdfToken::Array(arr));
            }
            b'/' => {
                pos += 1;
                while pos < len && !is_pdf_delim(stream[pos]) {
                    pos += 1;
                }
                operands.push(PdfToken::Other);
            }
            b'\'' => {
                pos += 1;
                if let Some(PdfToken::Str(s)) = operands.pop() {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&s);
                }
                operands.clear();
            }
            b'"' => {
                pos += 1;
                if let Some(PdfToken::Str(s)) = operands.pop() {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&s);
                }
                operands.clear();
            }
            _ => {
                let start = pos;
                while pos < len && !is_pdf_delim(stream[pos]) {
                    pos += 1;
                }
                if pos == start {
                    pos += 1;
                    continue;
                }
                let word = &stream[start..pos];
                if let Ok(s) = std::str::from_utf8(word) {
                    if let Ok(num) = s.parse::<f64>() {
                        operands.push(PdfToken::Number(num));
                        continue;
                    }
                }
                match word {
                    b"Tj" => {
                        if let Some(PdfToken::Str(s)) = operands.pop() {
                            out.push_str(&s);
                        }
                    }
                    b"TJ" => {
                        if let Some(PdfToken::Array(elems)) = operands.pop() {
                            for elem in elems {
                                match elem {
                                    PdfArrayElem::Str(s) => out.push_str(&s),
                                    PdfArrayElem::Kern(k) => {
                                        if k <= -150.0
                                            && !out.is_empty()
                                            && !out.ends_with(' ')
                                            && !out.ends_with('\n')
                                        {
                                            out.push(' ');
                                        }
                                    }
                                }
                            }
                        }
                    }
                    b"T*" | b"ET" => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                    }
                    b"Td" | b"TD" => {
                        let dy = match operands.last() {
                            Some(PdfToken::Number(n)) => *n,
                            _ => 0.0,
                        };
                        if dy.abs() > 0.5 && !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        } else if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('\n') {
                            out.push(' ');
                        }
                    }
                    _ => {}
                }
                operands.clear();
            }
        }
    }
}

fn is_pdf_delim(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t'
            | b'\r'
            | b'\n'
            | 0x0c
            | 0x00
            | b'('
            | b')'
            | b'<'
            | b'>'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'/'
            | b'%'
    )
}

fn skip_pdf_dict(stream: &[u8], mut pos: usize) -> usize {
    let mut depth = 0usize;
    while pos + 1 < stream.len() {
        if stream[pos] == b'<' && stream[pos + 1] == b'<' {
            depth += 1;
            pos += 2;
        } else if stream[pos] == b'>' && stream[pos + 1] == b'>' {
            depth = depth.saturating_sub(1);
            pos += 2;
            if depth == 0 {
                return pos;
            }
        } else {
            pos += 1;
        }
    }
    stream.len()
}

fn parse_pdf_literal_string(stream: &[u8], start: usize) -> (String, usize) {
    let mut pos = start + 1;
    let mut depth: usize = 1;
    let mut raw: Vec<u8> = Vec::new();
    while pos < stream.len() && depth > 0 {
        let b = stream[pos];
        pos += 1;
        match b {
            b'(' => {
                depth += 1;
                raw.push(b'(');
            }
            b')' => {
                depth -= 1;
                if depth > 0 {
                    raw.push(b')');
                }
            }
            b'\\' => {
                if pos >= stream.len() {
                    break;
                }
                let esc = stream[pos];
                pos += 1;
                match esc {
                    b'n' => raw.push(b'\n'),
                    b'r' => raw.push(b'\r'),
                    b't' => raw.push(b'\t'),
                    b'b' => raw.push(0x08),
                    b'f' => raw.push(0x0c),
                    b'(' => raw.push(b'('),
                    b')' => raw.push(b')'),
                    b'\\' => raw.push(b'\\'),
                    b'\r' => {
                        if stream.get(pos) == Some(&b'\n') {
                            pos += 1;
                        }
                    }
                    b'\n' => {}
                    b'0'..=b'7' => {
                        let mut oct = (esc - b'0') as u16;
                        for _ in 0..2 {
                            if let Some(&d @ b'0'..=b'7') = stream.get(pos) {
                                oct = (oct << 3) | u16::from(d - b'0');
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                        raw.push((oct & 0xff) as u8);
                    }
                    other => raw.push(other),
                }
            }
            other => raw.push(other),
        }
    }
    (decode_pdf_bytes(&raw), pos)
}

fn parse_pdf_hex_string(stream: &[u8], start: usize) -> (String, usize) {
    let mut pos = start + 1;
    let mut nibbles = Vec::new();
    while pos < stream.len() {
        let b = stream[pos];
        pos += 1;
        if b == b'>' {
            break;
        }
        match b {
            b'0'..=b'9' => nibbles.push(b - b'0'),
            b'a'..=b'f' => nibbles.push(b - b'a' + 10),
            b'A'..=b'F' => nibbles.push(b - b'A' + 10),
            _ => {}
        }
    }
    if nibbles.len() % 2 != 0 {
        nibbles.push(0);
    }
    let mut bytes = Vec::with_capacity(nibbles.len() / 2);
    for pair in nibbles.chunks_exact(2) {
        bytes.push((pair[0] << 4) | pair[1]);
    }
    (decode_pdf_bytes(&bytes), pos)
}

fn parse_pdf_array(stream: &[u8], start: usize) -> (Vec<PdfArrayElem>, usize) {
    let mut pos = start + 1;
    let mut elems = Vec::new();
    while pos < stream.len() {
        while pos < stream.len()
            && matches!(stream[pos], b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0x00)
        {
            pos += 1;
        }
        if pos >= stream.len() {
            break;
        }
        match stream[pos] {
            b']' => {
                pos += 1;
                break;
            }
            b'(' => {
                let (s, next) = parse_pdf_literal_string(stream, pos);
                pos = next;
                elems.push(PdfArrayElem::Str(s));
            }
            b'<' if stream.get(pos + 1) != Some(&b'<') => {
                let (s, next) = parse_pdf_hex_string(stream, pos);
                pos = next;
                elems.push(PdfArrayElem::Str(s));
            }
            _ => {
                let num_start = pos;
                while pos < stream.len() && !is_pdf_delim(stream[pos]) {
                    pos += 1;
                }
                if pos == num_start {
                    pos += 1;
                } else if let Ok(s) = std::str::from_utf8(&stream[num_start..pos]) {
                    if let Ok(v) = s.parse::<f64>() {
                        elems.push(PdfArrayElem::Kern(v));
                    }
                }
            }
        }
    }
    (elems, pos)
}

fn decode_pdf_bytes(raw: &[u8]) -> String {
    // UTF-16BE with BOM (0xFE 0xFF)
    if raw.len() >= 2 && raw[0] == 0xfe && raw[1] == 0xff {
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if let Ok(utf8) = std::str::from_utf8(raw) {
        return utf8.to_string();
    }
    // Fallback to ISO-8859-1 / PDFDocEncoding single-byte mapping
    raw.iter().map(|&b| char::from(b)).collect()
}

#[cfg(test)]
mod tests {
    use super::super::deflate::{adler32, deflate_store};
    use super::*;

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        out.extend_from_slice(&deflate_store(data));
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    #[test]
    fn pdf_extractor_inflates_flate_and_extracts_tj_text() {
        let content = b"BT /F1 12 Tf 72 720 Td (Hello \\(PDF\\)) Tj 0 -14 Td [(Vel) -200 (um) <2052757374>] TJ <FEFF00480069> ' ET";
        let compressed = zlib_stored(content);
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode /Length ");
        pdf.extend_from_slice(compressed.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");

        let text = extract_pdf_text(&pdf).unwrap();
        assert!(text.contains("Hello (PDF)"), "got: {text:?}");
        assert!(text.contains("Vel um Rust"), "got: {text:?}");
        assert!(text.contains("Hi"), "got: {text:?}");

        assert!(extract_pdf_text(b"not a pdf").is_err());
    }
}
