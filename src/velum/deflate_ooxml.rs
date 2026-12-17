//! XXE-impossible XML text extractor and DOCX / XLSX plain-text extractors.

use super::deflate::DeflateError;
use super::deflate_zip::{read_zip_entries, ZipEntry};

const MAX_XML_ENTITY_LEN: usize = 12;

/// Extract visible text from XML while being XXE-impossible by construction.
///
/// Ignores `<!DOCTYPE ...>` / `<!ENTITY ...>` declarations, comments, and processing
/// instructions; emits `<![CDATA[...]]>` verbatim; decodes standard XML entities
/// (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`) and decimal/hex numeric character references.
pub fn extract_xml_text(xml: &str) -> String {
    let mut scan_steps = 0usize;
    extract_xml_text_counted(xml, &mut scan_steps)
}

fn extract_xml_text_counted(xml: &str, entity_scan_steps: &mut usize) -> String {
    let bytes = xml.as_bytes();
    let len = bytes.len();
    let mut pos = 0;
    let mut out = String::new();

    while pos < len {
        if bytes[pos] == b'<' {
            // Comment: <!-- ... -->
            if xml[pos..].starts_with("<!--") {
                if let Some(end) = xml[pos + 4..].find("-->") {
                    pos = pos + 4 + end + 3;
                } else {
                    break;
                }
                continue;
            }
            // CDATA: <![CDATA[ ... ]]>
            if xml[pos..].starts_with("<![CDATA[") {
                if let Some(end) = xml[pos + 9..].find("]]>") {
                    out.push_str(&xml[pos + 9..pos + 9 + end]);
                    pos = pos + 9 + end + 3;
                } else {
                    out.push_str(&xml[pos + 9..]);
                    break;
                }
                continue;
            }
            // Processing instruction: <? ... ?>
            if xml[pos..].starts_with("<?") {
                if let Some(end) = xml[pos + 2..].find("?>") {
                    pos = pos + 2 + end + 2;
                } else {
                    break;
                }
                continue;
            }
            // DOCTYPE / ENTITY / declarations: <! ... > (respect nested [ ... ] subset)
            if xml[pos..].starts_with("<!") {
                pos = skip_xml_declaration(bytes, pos + 2);
                continue;
            }
            // Regular start/end/empty tag < ... >
            let tag_start = pos + 1;
            let tag_end = find_xml_tag_end(bytes, tag_start);
            let tag_inner = &xml[tag_start..tag_end.min(len)];
            emit_tag_separator(tag_inner, &mut out);
            pos = if tag_end < len { tag_end + 1 } else { len };
        } else if bytes[pos] == b'&' {
            if let Some((decoded, next_pos)) = decode_xml_entity(xml, pos, entity_scan_steps) {
                out.push(decoded);
                pos = next_pos;
            } else {
                out.push('&');
                pos += 1;
            }
        } else {
            let ch = xml[pos..].chars().next().unwrap_or('\0');
            out.push(ch);
            pos += ch.len_utf8();
        }
    }

    out
}

fn skip_xml_declaration(bytes: &[u8], mut pos: usize) -> usize {
    let mut bracket_depth: usize = 0;
    let mut quote: Option<u8> = None;
    while pos < bytes.len() {
        let b = bytes[pos];
        pos += 1;
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b'>' if bracket_depth == 0 => return pos,
            _ => {}
        }
    }
    bytes.len()
}

fn find_xml_tag_end(bytes: &[u8], mut pos: usize) -> usize {
    let mut quote: Option<u8> = None;
    while pos < bytes.len() {
        let b = bytes[pos];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else {
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'>' => return pos,
                _ => {}
            }
        }
        pos += 1;
    }
    bytes.len()
}

fn emit_tag_separator(tag_inner: &str, out: &mut String) {
    let trimmed = tag_inner.trim();
    let is_close = trimmed.starts_with('/');
    let name = trimmed
        .trim_start_matches('/')
        .split(|c: char| c.is_ascii_whitespace() || c == '/')
        .next()
        .unwrap_or("");
    let local = name.rsplit(':').next().unwrap_or(name);

    if !is_close {
        match local {
            "br" => out.push('\n'),
            "tab" => out.push('\t'),
            _ => {}
        }
        return;
    }

    match local {
        "p" | "div" | "li" | "tr" | "row" | "si" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
            if !out.is_empty() && !out.ends_with('\n') =>
        {
            out.push('\n');
        }
        "tc" | "td" | "th" if !out.is_empty() && !out.ends_with('\t') && !out.ends_with('\n') => {
            out.push('\t');
        }
        _ => {}
    }
}

fn decode_xml_entity(xml: &str, start: usize, scan_steps: &mut usize) -> Option<(char, usize)> {
    let rest_bytes = &xml.as_bytes()[start + 1..];
    let scan_limit = rest_bytes.len().min(MAX_XML_ENTITY_LEN + 1);
    let mut semi_rel = None;
    for (i, &b) in rest_bytes[..scan_limit].iter().enumerate() {
        *scan_steps += 1;
        if b == b';' {
            semi_rel = Some(i);
            break;
        }
    }
    let semi_rel = semi_rel?;
    if semi_rel == 0 {
        return None;
    }
    // Both `&` (at `start`) and `;` (at `start + 1 + semi_rel`) are ASCII bytes,
    // so both endpoints are guaranteed UTF-8 character boundaries.
    let entity = &xml[start + 1..start + 1 + semi_rel];
    let next_pos = start + 1 + semi_rel + 1;
    match entity {
        "amp" => Some(('&', next_pos)),
        "lt" => Some(('<', next_pos)),
        "gt" => Some(('>', next_pos)),
        "quot" => Some(('"', next_pos)),
        "apos" => Some(('\'', next_pos)),
        _ if entity.starts_with('#') => {
            let num = &entity[1..];
            let cp = if let Some(hex) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
                u32::from_str_radix(hex, 16).ok()?
            } else {
                num.parse::<u32>().ok()?
            };
            if cp == 0 {
                return None;
            }
            char::from_u32(cp).map(|ch| (ch, next_pos))
        }
        _ => None,
    }
}

/// Extract plain text from a `.docx` (OOXML WordprocessingML) ZIP archive.
pub fn extract_docx_text(archive: &[u8]) -> Result<String, DeflateError> {
    let entries = read_zip_entries(archive)?;
    let doc_entry = entries
        .iter()
        .find(|e| e.name == "word/document.xml")
        .ok_or_else(|| DeflateError::new("DOCX archive missing word/document.xml"))?;

    let mut sections = Vec::new();
    let doc_xml = std::str::from_utf8(&doc_entry.data)
        .map_err(|_| DeflateError::new("word/document.xml is not valid UTF-8"))?;
    let main_text = extract_xml_text(doc_xml).trim().to_string();
    if !main_text.is_empty() {
        sections.push(main_text);
    }

    let mut extras: Vec<&ZipEntry> = entries
        .iter()
        .filter(|e| {
            e.name.starts_with("word/")
                && e.name.ends_with(".xml")
                && (e.name.starts_with("word/header")
                    || e.name.starts_with("word/footer")
                    || e.name == "word/footnotes.xml")
        })
        .collect();
    extras.sort_by(|a, b| a.name.cmp(&b.name));
    for extra in extras {
        if let Ok(xml) = std::str::from_utf8(&extra.data) {
            let t = extract_xml_text(xml).trim().to_string();
            if !t.is_empty() {
                sections.push(t);
            }
        }
    }

    Ok(sections.join("\n"))
}

/// Extract plain text (tab-separated cells, newline-separated rows) from an `.xlsx` ZIP archive.
pub fn extract_xlsx_text(archive: &[u8]) -> Result<String, DeflateError> {
    let entries = read_zip_entries(archive)?;

    let shared_strings = entries
        .iter()
        .find(|e| e.name == "xl/sharedStrings.xml")
        .and_then(|e| std::str::from_utf8(&e.data).ok())
        .map(parse_xlsx_shared_strings)
        .unwrap_or_default();

    let mut sheets: Vec<&ZipEntry> = entries
        .iter()
        .filter(|e| e.name.starts_with("xl/worksheets/sheet") && e.name.ends_with(".xml"))
        .collect();
    if sheets.is_empty() {
        return Err(DeflateError::new(
            "XLSX archive missing xl/worksheets/sheet*.xml",
        ));
    }
    sheets.sort_by(|a, b| a.name.cmp(&b.name));

    let mut all_lines = Vec::new();
    for sheet in sheets {
        let xml = std::str::from_utf8(&sheet.data)
            .map_err(|_| DeflateError::new("XLSX worksheet XML is not valid UTF-8"))?;
        extract_xlsx_sheet_rows(xml, &shared_strings, &mut all_lines);
    }

    Ok(all_lines.join("\n"))
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut strings = Vec::new();
    let mut rest = xml;
    while let Some(si_start) = find_open_tag(rest, "si") {
        let after_open = &rest[si_start..];
        let Some(tag_gt) = after_open.find('>') else {
            break;
        };
        let body = &after_open[tag_gt + 1..];
        let Some(si_end) = body.find("</si>") else {
            break;
        };
        let si_inner = &body[..si_end];
        let cleaned = strip_tag_blocks(si_inner, "rPh");
        strings.push(extract_xml_text(&cleaned));
        rest = &body[si_end + 5..];
    }
    strings
}

fn strip_tag_blocks(xml: &str, tag: &str) -> String {
    let close_pat = format!("</{tag}>");
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = find_open_tag(rest, tag) {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        if let Some(end) = after.find(&close_pat) {
            rest = &after[end + close_pat.len()..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn extract_xlsx_sheet_rows(xml: &str, shared_strings: &[String], out_lines: &mut Vec<String>) {
    let mut rest = xml;
    while let Some(row_start) = find_open_tag(rest, "row") {
        let after_row = &rest[row_start..];
        let Some(gt) = after_row.find('>') else {
            break;
        };
        if after_row[..gt].ends_with('/') {
            rest = &after_row[gt + 1..];
            continue;
        }
        let row_body = &after_row[gt + 1..];
        let Some(row_end) = row_body.find("</row>") else {
            break;
        };
        let row_inner = &row_body[..row_end];
        let cells = parse_xlsx_row_cells(row_inner, shared_strings);
        if !cells.is_empty() {
            out_lines.push(cells.join("\t"));
        }
        rest = &row_body[row_end + 6..];
    }
}

fn parse_xlsx_row_cells(row_xml: &str, shared_strings: &[String]) -> Vec<String> {
    let mut cells = Vec::new();
    let mut rest = row_xml;
    while let Some(c_start) = find_open_tag(rest, "c") {
        let after_c = &rest[c_start..];
        let Some(gt) = after_c.find('>') else {
            break;
        };
        let open_tag = &after_c[..gt];
        if open_tag.ends_with('/') {
            rest = &after_c[gt + 1..];
            continue;
        }
        let body = &after_c[gt + 1..];
        let Some(c_end) = body.find("</c>") else {
            break;
        };
        let cell_inner = &body[..c_end];
        let cell_type = extract_attr(open_tag, "t");
        let val = match cell_type {
            Some("s") => extract_inner_tag(cell_inner, "v")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .and_then(|idx| shared_strings.get(idx).cloned())
                .unwrap_or_default(),
            Some("inlineStr") => extract_inner_tag(cell_inner, "is")
                .map(extract_xml_text)
                .unwrap_or_default(),
            _ => extract_inner_tag(cell_inner, "v")
                .map(extract_xml_text)
                .unwrap_or_default(),
        };
        let trimmed = val.trim().to_string();
        if !trimmed.is_empty() {
            cells.push(trimmed);
        }
        rest = &body[c_end + 4..];
    }
    cells
}

fn find_open_tag(xml: &str, tag: &str) -> Option<usize> {
    let needle = format!("<{tag}");
    let mut offset = 0;
    while let Some(rel) = xml[offset..].find(&needle) {
        let pos = offset + rel;
        let after_idx = pos + needle.len();
        let next_byte = xml.as_bytes().get(after_idx).copied();
        if matches!(next_byte, Some(b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r')) {
            return Some(pos);
        }
        offset = pos + 1;
    }
    None
}

fn extract_inner_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let start = find_open_tag(xml, tag)?;
    let after = &xml[start..];
    let gt = after.find('>')?;
    if after[..gt].ends_with('/') {
        return Some("");
    }
    let body = &after[gt + 1..];
    let close = format!("</{tag}>");
    let end = body.find(&close)?;
    Some(&body[..end])
}

fn extract_attr<'a>(open_tag: &'a str, attr: &str) -> Option<&'a str> {
    let bytes = open_tag.as_bytes();
    let attr_bytes = attr.as_bytes();
    let mut i = 0;
    while i + attr_bytes.len() + 2 < bytes.len() {
        if bytes[i].is_ascii_whitespace()
            && open_tag[i + 1..].starts_with(attr)
            && bytes.get(i + 1 + attr_bytes.len()) == Some(&b'=')
        {
            let q_pos = i + 2 + attr_bytes.len();
            let q = *bytes.get(q_pos)?;
            if q == b'"' || q == b'\'' {
                let val_start = q_pos + 1;
                let rest = &open_tag[val_start..];
                let end = rest.find(q as char)?;
                return Some(&rest[..end]);
            }
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::deflate_zip::write_zip_stored;
    use super::*;

    #[test]
    fn xml_extractor_ignores_xxe_and_decodes_entities() {
        let hostile = r#"<?xml version="1.0"?>
<!DOCTYPE foo [
  <!ENTITY xxe SYSTEM "file:///etc/passwd">
]>
<!-- hidden comment -->
<doc><p>Hello &amp; &lt;world&gt; &#65; &#x42; &xxe;</p><p><![CDATA[raw <tag> &amp;]]></p></doc>"#;
        let text = extract_xml_text(hostile);
        assert!(text.contains("Hello & <world> A B &xxe;"));
        assert!(text.contains("raw <tag> &amp;"));
        assert!(!text.contains("hidden comment"));
        assert!(!text.contains("file:///etc/passwd"));
    }

    #[test]
    fn docx_and_xlsx_extractors_work_on_ooxml_archives() {
        let docx_xml = r#"<w:document><w:body><w:p><w:r><w:t>Hel</w:t></w:r><w:r><w:t>lo Velum</w:t></w:r></w:p><w:p><w:r><w:t>Second line</w:t></w:r></w:p></w:body></w:document>"#;
        let docx = write_zip_stored(&[("word/document.xml", docx_xml.as_bytes())]);
        let extracted_docx = extract_docx_text(&docx).unwrap();
        assert_eq!(extracted_docx, "Hello Velum\nSecond line");

        let shared = r#"<sst><si><t>Name</t></si><si><t>Score</t></si><si><t>Alice</t></si></sst>"#;
        let sheet1 = r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>99</v></c></row></sheetData></worksheet>"#;
        let xlsx = write_zip_stored(&[
            ("xl/sharedStrings.xml", shared.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1.as_bytes()),
        ]);
        let extracted_xlsx = extract_xlsx_text(&xlsx).unwrap();
        assert_eq!(extracted_xlsx, "Name\tScore\nAlice\t99");
    }

    #[test]
    fn xml_entity_scan_is_linear_on_unterminated_entities() {
        let measure = |reps: usize| -> (usize, String) {
            let input = "&#x41".repeat(reps);
            let mut steps = 0usize;
            let out = extract_xml_text_counted(&input, &mut steps);
            (steps, out)
        };

        let n = 500usize;
        let (steps_n, out_n) = measure(n);
        let (steps_4n, out_4n) = measure(4 * n);
        assert_eq!(out_n.len(), 5 * n);
        assert_eq!(out_4n.len(), 20 * n);
        assert!(
            steps_4n <= steps_n.saturating_mul(5),
            "entity scan must scale linearly (steps_n={steps_n}, steps_4n={steps_4n})"
        );
        assert!(
            steps_4n <= 4 * n * 16,
            "entity scan work per '&' must be O(1) (steps_4n={steps_4n})"
        );
    }
}
