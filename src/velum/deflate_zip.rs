//! Zip-bomb-safe PKZIP archive reader, stored-method ZIP writer, and IEEE CRC-32.

use super::deflate::{
    inflate_raw, DeflateError, MAX_ZIP_RATIO, MAX_ZIP_RAW_BYTES, MAX_ZIP_UNCOMPRESSED_BYTES,
};

/// An extracted file entry from a ZIP archive.
#[derive(Debug, Clone)]
pub struct ZipEntry {
    pub name: String,
    pub data: Vec<u8>,
}

const CRC32_IEEE_POLY: u32 = 0xedb8_8320;

const fn build_crc32_ieee_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32_IEEE_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_IEEE_TABLE: [u32; 256] = build_crc32_ieee_table();

pub(super) fn crc32_ieee(data: &[u8]) -> u32 {
    let mut state = 0xffff_ffff_u32;
    for &b in data {
        let idx = ((state ^ u32::from(b)) & 0xff) as usize;
        state = (state >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    !state
}

fn read_u16_le_at(buf: &[u8], off: usize) -> Result<u16, DeflateError> {
    if buf.len().saturating_sub(off) < 2 {
        return Err(DeflateError::new("unexpected EOF reading u16"));
    }
    Ok(u16::from_le_bytes([buf[off], buf[off + 1]]))
}

fn read_u32_le_at(buf: &[u8], off: usize) -> Result<u32, DeflateError> {
    if buf.len().saturating_sub(off) < 4 {
        return Err(DeflateError::new("unexpected EOF reading u32"));
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

/// Write a standard stored-method PKZIP archive containing `entries`.
pub fn write_zip_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();

    for &(name, data) in entries {
        let local_offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;

        // Local file header
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0x0800_u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central_dir.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&0x0800_u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u32.to_le_bytes());
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central_dir);

    // End of Central Directory record
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn validate_zip_path(name: &str) -> Result<(), DeflateError> {
    if name.is_empty() {
        return Err(DeflateError::new("empty ZIP entry path"));
    }
    if name.contains('\0') {
        return Err(DeflateError::new("NUL byte in ZIP entry path"));
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return Err(DeflateError::new(format!(
            "absolute ZIP entry path rejected: {name}"
        )));
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        return Err(DeflateError::new(format!(
            "drive-prefixed ZIP entry path rejected: {name}"
        )));
    }
    for segment in name.split(['/', '\\']) {
        if segment == ".." {
            return Err(DeflateError::new(format!(
                "path traversal in ZIP entry rejected: {name}"
            )));
        }
    }
    Ok(())
}

/// Read all file entries from a ZIP archive via its End-of-Central-Directory and Central Directory.
///
/// Rejects path traversal (`..`), absolute paths, encrypted entries, invalid CRCs,
/// raw archives exceeding [`MAX_ZIP_RAW_BYTES`] (50 MiB), cumulative output exceeding
/// [`MAX_ZIP_UNCOMPRESSED_BYTES`] (512 MiB), and decompression ratios exceeding
/// [`MAX_ZIP_RATIO`] (200x).
pub fn read_zip_entries(archive: &[u8]) -> Result<Vec<ZipEntry>, DeflateError> {
    if archive.len() > MAX_ZIP_RAW_BYTES {
        return Err(DeflateError::new(format!(
            "ZIP archive size {} exceeds {} byte limit",
            archive.len(),
            MAX_ZIP_RAW_BYTES
        )));
    }
    if archive.len() < 22 {
        return Err(DeflateError::new("ZIP archive too small for EOCD record"));
    }

    // Locate End of Central Directory (0x06054b50) scanning backwards.
    let min_eocd_pos = archive.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (min_eocd_pos..=archive.len() - 22).rev() {
        if read_u32_le_at(archive, pos)? == 0x0605_4b50 {
            let comment_len = usize::from(read_u16_le_at(archive, pos + 20)?);
            if pos + 22 + comment_len == archive.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd_pos =
        eocd_pos.ok_or_else(|| DeflateError::new("ZIP End-of-Central-Directory not found"))?;

    let disk_num = read_u16_le_at(archive, eocd_pos + 4)?;
    let cd_disk = read_u16_le_at(archive, eocd_pos + 6)?;
    let total_entries = read_u16_le_at(archive, eocd_pos + 10)?;
    let cd_size = read_u32_le_at(archive, eocd_pos + 12)?;
    let cd_offset = read_u32_le_at(archive, eocd_pos + 16)?;

    if disk_num != 0 || cd_disk != 0 {
        return Err(DeflateError::new(
            "multi-disk ZIP archives are not supported",
        ));
    }
    if total_entries == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff {
        return Err(DeflateError::new("ZIP64 archives are not supported"));
    }

    let cd_start = cd_offset as usize;
    let cd_end = cd_start
        .checked_add(cd_size as usize)
        .ok_or_else(|| DeflateError::new("central directory offset overflow"))?;
    if cd_end > eocd_pos {
        return Err(DeflateError::new(
            "central directory extends past EOCD record",
        ));
    }

    let mut entries = Vec::with_capacity(usize::from(total_entries));
    let mut pos = cd_start;
    let mut total_uncompressed: usize = 0;

    for _ in 0..total_entries {
        if cd_end.saturating_sub(pos) < 46 {
            return Err(DeflateError::new("truncated central directory header"));
        }
        if read_u32_le_at(archive, pos)? != 0x0201_4b50 {
            return Err(DeflateError::new("invalid central directory signature"));
        }
        let flags = read_u16_le_at(archive, pos + 8)?;
        if (flags & 0x0001) != 0 {
            return Err(DeflateError::new("encrypted ZIP entries are not supported"));
        }
        let method = read_u16_le_at(archive, pos + 10)?;
        let expected_crc = read_u32_le_at(archive, pos + 16)?;
        let comp_size = read_u32_le_at(archive, pos + 20)? as usize;
        let uncomp_size = read_u32_le_at(archive, pos + 24)? as usize;
        let name_len = usize::from(read_u16_le_at(archive, pos + 28)?);
        let extra_len = usize::from(read_u16_le_at(archive, pos + 30)?);
        let comment_len = usize::from(read_u16_le_at(archive, pos + 32)?);
        let local_offset = read_u32_le_at(archive, pos + 42)? as usize;

        let name_start = pos + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| DeflateError::new("entry name length overflow"))?;
        let next_pos = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| DeflateError::new("central directory entry overflow"))?;
        if next_pos > cd_end {
            return Err(DeflateError::new(
                "central directory entry exceeds directory bounds",
            ));
        }

        let name = std::str::from_utf8(&archive[name_start..name_end])
            .map_err(|_| DeflateError::new("non-UTF-8 ZIP entry name"))?
            .to_string();
        validate_zip_path(&name)?;

        pos = next_pos;

        // Skip explicit directory entries.
        if name.ends_with('/') && uncomp_size == 0 && comp_size == 0 {
            continue;
        }

        // Zip-bomb pre-checks before allocation or inflation.
        if total_uncompressed.saturating_add(uncomp_size) > MAX_ZIP_UNCOMPRESSED_BYTES {
            return Err(DeflateError::new(
                "ZIP bomb detected: cumulative uncompressed size exceeds 512 MiB",
            ));
        }
        if uncomp_size > 0 {
            if comp_size == 0 {
                return Err(DeflateError::new(
                    "ZIP bomb detected: non-zero uncompressed size with zero compressed bytes",
                ));
            }
            if uncomp_size > comp_size.saturating_mul(MAX_ZIP_RATIO) {
                return Err(DeflateError::new(format!(
                    "ZIP bomb detected: entry '{name}' exceeds {MAX_ZIP_RATIO}x ratio"
                )));
            }
        }

        // Validate local file header.
        if archive.len().saturating_sub(local_offset) < 30 {
            return Err(DeflateError::new("truncated local file header"));
        }
        if read_u32_le_at(archive, local_offset)? != 0x0403_4b50 {
            return Err(DeflateError::new("invalid local file header signature"));
        }
        let lfh_name_len = usize::from(read_u16_le_at(archive, local_offset + 26)?);
        let lfh_extra_len = usize::from(read_u16_le_at(archive, local_offset + 28)?);
        let data_start = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or_else(|| DeflateError::new("local file header offset overflow"))?;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| DeflateError::new("compressed payload length overflow"))?;
        if data_end > cd_start {
            return Err(DeflateError::new(
                "compressed payload extends into central directory",
            ));
        }

        let comp_slice = &archive[data_start..data_end];
        let data = match method {
            0 => {
                if comp_size != uncomp_size {
                    return Err(DeflateError::new(
                        "stored ZIP entry compressed/uncompressed size mismatch",
                    ));
                }
                comp_slice.to_vec()
            }
            8 => {
                let remaining_budget = MAX_ZIP_UNCOMPRESSED_BYTES - total_uncompressed;
                let ratio_budget = comp_size.saturating_mul(MAX_ZIP_RATIO);
                let max_entry_out = remaining_budget.min(ratio_budget);
                inflate_raw(comp_slice, max_entry_out)?
            }
            other => {
                return Err(DeflateError::new(format!(
                    "unsupported ZIP compression method {other}"
                )));
            }
        };

        if data.len() != uncomp_size {
            return Err(DeflateError::new(format!(
                "ZIP entry '{name}' size mismatch: header {uncomp_size}, actual {}",
                data.len()
            )));
        }
        let actual_crc = crc32_ieee(&data);
        if actual_crc != expected_crc {
            return Err(DeflateError::new(format!(
                "ZIP entry '{name}' CRC-32 mismatch"
            )));
        }

        total_uncompressed = total_uncompressed.saturating_add(data.len());
        if total_uncompressed > archive.len().saturating_mul(MAX_ZIP_RATIO) {
            return Err(DeflateError::new(format!(
                "ZIP bomb detected: aggregate expansion exceeds {MAX_ZIP_RATIO}x archive size"
            )));
        }

        entries.push(ZipEntry { name, data });
    }

    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zip_roundtrip_and_security_guards() {
        let zip = write_zip_stored(&[
            ("hello.txt", b"Hello Velum"),
            ("nested/data.json", br#"{"ok":true}"#),
        ]);
        let entries = read_zip_entries(&zip).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "hello.txt");
        assert_eq!(entries[0].data, b"Hello Velum");
        assert_eq!(entries[1].name, "nested/data.json");

        let bad_traversal = write_zip_stored(&[("../etc/passwd", b"root")]);
        assert!(read_zip_entries(&bad_traversal).is_err());

        let bad_abs = write_zip_stored(&[("/etc/passwd", b"root")]);
        assert!(read_zip_entries(&bad_abs).is_err());

        let bad_drive = write_zip_stored(&[("C:\\evil.txt", b"x")]);
        assert!(read_zip_entries(&bad_drive).is_err());

        let mut bad_crc = zip.clone();
        bad_crc[30 + 9] ^= 0x01;
        assert!(read_zip_entries(&bad_crc).is_err());
    }
}
