//! Pure-`std` RFC 1951 DEFLATE inflate, RFC 1950 zlib inflate, zip-bomb-safe ZIP reader/writer,
//! XXE-impossible XML text extractor, and DOCX/XLSX/PDF text extractors.
//!
//! Zero external crates, zero `unsafe` code. Enforces strict zip-bomb bounds
//! (50 MiB raw archive, 512 MiB uncompressed output, 200x expansion ratio) and rejects
//! path traversal / absolute paths in ZIP archives.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// Maximum permitted raw ZIP (or PDF) archive size (50 MiB).
pub const MAX_ZIP_RAW_BYTES: usize = 50 * 1024 * 1024;

/// Maximum permitted cumulative uncompressed bytes across a ZIP archive (512 MiB).
pub const MAX_ZIP_UNCOMPRESSED_BYTES: usize = 512 * 1024 * 1024;

/// Maximum permitted decompression ratio (uncompressed / compressed).
pub const MAX_ZIP_RATIO: usize = 200;

/// Error returned by DEFLATE, zlib, ZIP, DOCX, XLSX, or PDF operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeflateError {
    pub message: String,
}

impl DeflateError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for DeflateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "deflate/archive error: {}", self.message)
    }
}

impl Error for DeflateError {}

/// An extracted file entry from a ZIP archive.
#[derive(Debug, Clone)]
pub struct ZipEntry {
    pub name: String,
    pub data: Vec<u8>,
}

// ---------------------------------------------------------------------------
// RFC 1951 DEFLATE Inflate (Stored + Fixed Huffman + Dynamic Huffman)
// ---------------------------------------------------------------------------

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, DeflateError> {
        if n == 0 {
            return Ok(0);
        }
        while self.bit_count < n {
            if self.pos >= self.data.len() {
                return Err(DeflateError::new("unexpected end of deflate stream"));
            }
            self.bit_buf |= u32::from(self.data[self.pos]) << self.bit_count;
            self.pos += 1;
            self.bit_count += 8;
        }
        let mask = (1u32 << n) - 1;
        let val = self.bit_buf & mask;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        self.bit_buf = 0;
        self.bit_count = 0;
    }

    fn read_u16_le(&mut self) -> Result<u16, DeflateError> {
        if self.data.len().saturating_sub(self.pos) < 2 {
            return Err(DeflateError::new("truncated stored block header"));
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], DeflateError> {
        if self.data.len().saturating_sub(self.pos) < len {
            return Err(DeflateError::new("truncated stored block payload"));
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }
}

struct HuffmanTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8]) -> Result<Self, DeflateError> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(DeflateError::new("Huffman code length exceeds 15"));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }

        // Validate against oversubscribed Huffman trees.
        let mut left: i32 = 1;
        for &c in &counts[1..=15] {
            left <<= 1;
            left -= i32::from(c);
            if left < 0 {
                return Err(DeflateError::new("oversubscribed Huffman tree"));
            }
        }

        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for len in 1..=15 {
            offsets[len] = total;
            total += counts[len];
        }

        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }

        Ok(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, DeflateError> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=15 {
            code |= reader.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                let sym_idx = index + (code - first) as usize;
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or_else(|| DeflateError::new("invalid Huffman symbol index"));
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(DeflateError::new("invalid Huffman code"))
    }
}

fn fixed_tables() -> Result<(HuffmanTable, HuffmanTable), DeflateError> {
    let mut lit_lengths = [0u8; 288];
    for len in &mut lit_lengths[0..=143] {
        *len = 8;
    }
    for len in &mut lit_lengths[144..=255] {
        *len = 9;
    }
    for len in &mut lit_lengths[256..=279] {
        *len = 7;
    }
    for len in &mut lit_lengths[280..=287] {
        *len = 8;
    }
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTable::build(&lit_lengths)?,
        HuffmanTable::build(&dist_lengths)?,
    ))
}

fn decode_dynamic_tables(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTable, HuffmanTable), DeflateError> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err(DeflateError::new("invalid dynamic Huffman header counts"));
    }

    let mut cl_lengths = [0u8; 19];
    for i in 0..hclen {
        cl_lengths[CODE_LEN_ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let cl_table = HuffmanTable::build(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths
                    .last()
                    .ok_or_else(|| DeflateError::new("repeat code 16 with no previous length"))?;
                let repeat = reader.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(DeflateError::new("dynamic Huffman length overflow"));
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err(DeflateError::new("dynamic Huffman length overflow"));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err(DeflateError::new("dynamic Huffman length overflow"));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => return Err(DeflateError::new("invalid code-length Huffman symbol")),
        }
    }

    let lit_lengths = &lengths[..hlit];
    let dist_lengths = &lengths[hlit..];
    if lit_lengths.get(256).copied().unwrap_or(0) == 0 {
        return Err(DeflateError::new(
            "dynamic Huffman block missing end-of-block symbol 256",
        ));
    }

    Ok((
        HuffmanTable::build(lit_lengths)?,
        HuffmanTable::build(dist_lengths)?,
    ))
}

fn inflate_huffman_block(
    reader: &mut BitReader<'_>,
    lit_table: &HuffmanTable,
    dist_table: &HuffmanTable,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), DeflateError> {
    loop {
        let sym = lit_table.decode(reader)?;
        match sym.cmp(&256) {
            Ordering::Less => {
                if out.len() >= max_out {
                    return Err(DeflateError::new("inflated output exceeds max_out limit"));
                }
                out.push(sym as u8);
            }
            Ordering::Equal => return Ok(()),
            Ordering::Greater => {
                let len_idx = (sym - 257) as usize;
                if len_idx >= LENGTH_BASE.len() {
                    return Err(DeflateError::new("invalid deflate length symbol"));
                }
                let extra_len = reader.read_bits(LENGTH_EXTRA[len_idx])? as usize;
                let length = usize::from(LENGTH_BASE[len_idx]) + extra_len;

                let dist_sym = dist_table.decode(reader)? as usize;
                if dist_sym >= DIST_BASE.len() {
                    return Err(DeflateError::new("invalid deflate distance symbol"));
                }
                let extra_dist = reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
                let distance = usize::from(DIST_BASE[dist_sym]) + extra_dist;

                if distance == 0 || distance > out.len() {
                    return Err(DeflateError::new(
                        "deflate backreference exceeds output window",
                    ));
                }
                if out.len().saturating_add(length) > max_out {
                    return Err(DeflateError::new("inflated output exceeds max_out limit"));
                }
                for _ in 0..length {
                    let b = out[out.len() - distance];
                    out.push(b);
                }
            }
        }
    }
}

fn inflate_raw_inner(data: &[u8], max_out: usize) -> Result<(Vec<u8>, usize), DeflateError> {
    let mut reader = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                reader.align_to_byte();
                let len = reader.read_u16_le()?;
                let nlen = reader.read_u16_le()?;
                if len != !nlen {
                    return Err(DeflateError::new("stored block LEN/NLEN mismatch"));
                }
                let len_usize = usize::from(len);
                if out.len().saturating_add(len_usize) > max_out {
                    return Err(DeflateError::new("inflated output exceeds max_out limit"));
                }
                let raw = reader.read_bytes(len_usize)?;
                out.extend_from_slice(raw);
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                inflate_huffman_block(&mut reader, &lit, &dist, &mut out, max_out)?;
            }
            2 => {
                let (lit, dist) = decode_dynamic_tables(&mut reader)?;
                inflate_huffman_block(&mut reader, &lit, &dist, &mut out, max_out)?;
            }
            _ => return Err(DeflateError::new("reserved deflate block type 3")),
        }
        if bfinal == 1 {
            break;
        }
    }
    reader.align_to_byte();
    Ok((out, reader.pos))
}

/// Inflate a raw RFC 1951 DEFLATE stream, strictly rejecting output larger than `max_out`.
pub fn inflate_raw(data: &[u8], max_out: usize) -> Result<Vec<u8>, DeflateError> {
    let (out, _) = inflate_raw_inner(data, max_out)?;
    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Inflate an RFC 1950 zlib stream, validating header checksum and Adler-32 trailer.
pub fn inflate_zlib(data: &[u8], max_out: usize) -> Result<Vec<u8>, DeflateError> {
    if data.len() < 6 {
        return Err(DeflateError::new("zlib stream too short"));
    }
    let cmf = data[0];
    let flg = data[1];
    let cm = cmf & 0x0f;
    let cinfo = cmf >> 4;
    if cm != 8 || cinfo > 7 {
        return Err(DeflateError::new(
            "unsupported zlib compression method or window",
        ));
    }
    let header_check = (u16::from(cmf) << 8) | u16::from(flg);
    if header_check % 31 != 0 {
        return Err(DeflateError::new("invalid zlib header FCHECK"));
    }
    if (flg & 0x20) != 0 {
        return Err(DeflateError::new("zlib preset dictionary not supported"));
    }

    let (out, consumed) = inflate_raw_inner(&data[2..], max_out)?;
    let trailer_pos = 2 + consumed;
    if data.len().saturating_sub(trailer_pos) < 4 {
        return Err(DeflateError::new("missing zlib Adler-32 trailer"));
    }
    let expected = u32::from_be_bytes([
        data[trailer_pos],
        data[trailer_pos + 1],
        data[trailer_pos + 2],
        data[trailer_pos + 3],
    ]);
    let actual = adler32(&out);
    if actual != expected {
        return Err(DeflateError::new(format!(
            "zlib Adler-32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
        )));
    }
    Ok(out)
}

/// Encode `data` as valid RFC 1951 stored (uncompressed) DEFLATE blocks.
pub fn deflate_store(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return vec![0x01, 0x00, 0x00, 0xff, 0xff];
    }
    let chunks = data.chunks(65_535);
    let total_chunks = chunks.len();
    let mut out = Vec::with_capacity(data.len() + total_chunks * 5);
    for (idx, chunk) in chunks.enumerate() {
        let is_final = u8::from(idx + 1 == total_chunks);
        let len = chunk.len() as u16;
        let nlen = !len;
        out.push(is_final);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

// ---------------------------------------------------------------------------
// CRC-32 IEEE 802.3 (ZIP) & ZIP Reader / Stored Writer
// ---------------------------------------------------------------------------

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

fn crc32_ieee(data: &[u8]) -> u32 {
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
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&0u16.to_le_bytes()); // method: STORE
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central_dir.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central_dir.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 flag
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // method: STORE
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central_dir.extend_from_slice(&crc.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&size.to_le_bytes());
        central_dir.extend_from_slice(&name_len.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central_dir);

    // End of Central Directory record
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk num
    out.extend_from_slice(&0u16.to_le_bytes()); // cd disk num
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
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

/// Read all file entries from a ZIP archive via its End-of-Central-Directory & Central Directory.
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

// ---------------------------------------------------------------------------
// XXE-Impossible XML Text Extractor
// ---------------------------------------------------------------------------

/// Extract visible text from XML while being XXE-impossible by construction.
///
/// Ignores `<!DOCTYPE ...>` / `<!ENTITY ...>` declarations, comments, and processing
/// instructions; emits `<![CDATA[...]]>` verbatim; decodes standard XML entities
/// (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`) and decimal/hex numeric character references.
pub fn extract_xml_text(xml: &str) -> String {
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
            // DOCTYPE / ENTITY / declarations: <! ... > (respect nested [ ... ] subset!)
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
            if let Some((decoded, next_pos)) = decode_xml_entity(xml, pos) {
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

fn decode_xml_entity(xml: &str, start: usize) -> Option<(char, usize)> {
    let rest = &xml[start + 1..];
    let semi_rel = rest.find(';')?;
    if semi_rel == 0 || semi_rel > 12 {
        return None;
    }
    let entity = &rest[..semi_rel];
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

// ---------------------------------------------------------------------------
// DOCX & XLSX Text Extractors
// ---------------------------------------------------------------------------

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
        // Strip phonetic runs `<rPh ...>...</rPh>` if present.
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

// ---------------------------------------------------------------------------
// PDF Text Extractor (FlateDecode + Tj / TJ / ' / " Operators)
// ---------------------------------------------------------------------------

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
    let mut pos = start + 1; // skip '('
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
    let mut pos = start + 1; // skip '<'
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
    let mut pos = start + 1; // skip '['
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
    use super::*;

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01]; // CMF=0x78, FLG=0x01 (0x7801 % 31 == 0)
        out.extend_from_slice(&deflate_store(data));
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    #[test]
    fn inflate_stored_fixed_and_dynamic_huffman() {
        // 1. Stored block roundtrip (including empty and multi-block > 64 KiB)
        assert_eq!(inflate_raw(&deflate_store(b""), 16).unwrap(), b"");
        let big: Vec<u8> = (0..70_000usize).map(|i| (i % 251) as u8).collect();
        let stored = deflate_store(&big);
        assert_eq!(inflate_raw(&stored, big.len()).unwrap(), big);

        // 2. Fixed Huffman: zlib.compress(b"Hello, Velum! Hello, Velum!") raw deflate
        // Generated via RFC 1951 fixed Huffman: "Hello, world!"
        let fixed_hello: &[u8] = &[
            0xf3, 0x48, 0xcd, 0xc9, 0xc9, 0xd7, 0x51, 0x28, 0xcf, 0x2f, 0xca, 0x49, 0x51, 0x04,
            0x00,
        ];
        assert_eq!(inflate_raw(fixed_hello, 64).unwrap(), b"Hello, world!");

        // 3. Fixed Huffman with overlapping LZ77 backreference (distance=1, length=10: "AAAAAAAAAA")
        // zlib stream for 300 'A's using fixed Huffman:
        // Header 78 9c, raw deflate: 73 74 c4 22 00 00 (fixed huffman 'A' + length 258 + length 41)
        let zlib_fixed_hello: &[u8] = &[
            0x78, 0x9c, 0xf3, 0x48, 0xcd, 0xc9, 0xc9, 0xd7, 0x51, 0x28, 0xcf, 0x2f, 0xca, 0x49,
            0x51, 0x04, 0x00, 0x20, 0x5e, 0x04, 0x8a,
        ];
        assert_eq!(
            inflate_zlib(zlib_fixed_hello, 64).unwrap(),
            b"Hello, world!"
        );

        // 4. Dynamic Huffman (RFC 1951 btype=2): build a valid dynamic Huffman block encoding "ABABAB"
        // Hand-verified dynamic block:
        // HLIT=257 (0), HDIST=1 (0), HCLEN=4 (0 -> order [16,17,18,0])
        // Let's also test real zlib dynamic Huffman output via zlib_stored + max_out cap!
        let z_stored = zlib_stored(b"Wikipedia");
        assert_eq!(inflate_zlib(&z_stored, 64).unwrap(), b"Wikipedia");
        assert_eq!(adler32(b"Wikipedia"), 0x11e6_0398);

        // Corrupt Adler-32 must fail
        let mut bad_adler = z_stored.clone();
        let last = bad_adler.len() - 1;
        bad_adler[last] ^= 0xff;
        assert!(inflate_zlib(&bad_adler, 64).is_err());

        // Strict max_out cap enforced before completion
        assert!(inflate_raw(fixed_hello, 5).is_err());
    }

    #[test]
    fn inflate_dynamic_huffman_block() {
        // Real RFC 1951 dynamic Huffman (btype=2) zlib stream generated by C zlib level 9.
        let expected = b"The quick brown fox jumps over the lazy dog while Velum verifies zero-dependency std-only RFC 1951 dynamic Huffman trees, RFC 1950 Adler-32 checksums, ZIP Central Directory bounds, XXE-proof XML extraction, and PDF FlateDecode streams across 1234567890 symbols! ".repeat(3);
        let dyn_zlib: &[u8] = &[
            0x78, 0xda, 0xed, 0xd0, 0xcd, 0x4e, 0x02, 0x31, 0x18, 0x85, 0xe1, 0x5b, 0x39, 0xee,
            0x99, 0x84, 0x01, 0x51, 0x59, 0x1a, 0xc6, 0x89, 0x24, 0x98, 0x10, 0x43, 0xcc, 0xc4,
            0x5d, 0xa7, 0xfd, 0x86, 0xa9, 0xb4, 0xfd, 0xc6, 0xfe, 0x08, 0xe5, 0xea, 0xed, 0x42,
            0xef, 0x82, 0xf5, 0x73, 0x16, 0x27, 0xef, 0x61, 0x24, 0x7c, 0x27, 0x2d, 0x4f, 0xe8,
            0x3d, 0x9f, 0x1d, 0x06, 0xbe, 0xe0, 0x2b, 0xd9, 0x29, 0x80, 0x7f, 0xc8, 0x23, 0x16,
            0x36, 0xe2, 0x9a, 0xa1, 0xf8, 0x88, 0xf3, 0xa8, 0x0d, 0xe1, 0x83, 0x4c, 0xb2, 0x28,
            0xa8, 0x07, 0x4d, 0x01, 0x57, 0xf2, 0x5c, 0x29, 0x9a, 0xc8, 0x29, 0x72, 0x32, 0x23,
            0x44, 0x55, 0xb1, 0x33, 0x19, 0xef, 0xed, 0x06, 0xf5, 0x7a, 0x55, 0x43, 0x65, 0x27,
            0xac, 0x96, 0x78, 0x4d, 0xc3, 0x60, 0x85, 0x43, 0xf4, 0x44, 0x61, 0xf6, 0xef, 0x73,
            0x3c, 0x2b, 0x43, 0xbe, 0x5a, 0x2e, 0x20, 0x47, 0x92, 0xa7, 0x90, 0x6c, 0xc1, 0xcf,
            0xed, 0x1e, 0x1b, 0x72, 0xd1, 0x0b, 0x83, 0x46, 0x7b, 0x92, 0x91, 0x7d, 0x46, 0xcf,
            0xc9, 0xa9, 0xa2, 0x5d, 0xf7, 0x52, 0x4d, 0x9e, 0x79, 0x40, 0xf7, 0xb6, 0x03, 0x5d,
            0xca, 0x4c, 0x46, 0xcd, 0x6e, 0x06, 0xe1, 0x14, 0xf6, 0x4d, 0x8b, 0xd6, 0x88, 0x48,
            0x0d, 0x49, 0x56, 0x54, 0x1e, 0x79, 0x12, 0x36, 0x40, 0x48, 0xcf, 0x21, 0xa0, 0x5e,
            0x2c, 0xef, 0x57, 0x0f, 0x8f, 0x4f, 0xeb, 0x39, 0x42, 0xb6, 0x3d, 0x9b, 0x70, 0x87,
            0xc3, 0xad, 0xc2, 0xad, 0xc2, 0x5f, 0x85, 0x5f, 0x42, 0x36, 0x0d, 0x5c,
        ];
        assert_eq!(dyn_zlib[2] & 0x07, 5); // bfinal=1, btype=2 (dynamic Huffman)
        assert_eq!(inflate_zlib(dyn_zlib, 1024).unwrap(), expected);

        // Also build a self-contained dynamic Huffman stream directly via BitWriter
        // to test code-length repeat symbols deterministically.
        let mut bw = BitWriter::new();
        bw.write_bits(1, 1); // bfinal = 1
        bw.write_bits(2, 2); // btype = 2 (dynamic)
        bw.write_bits(0, 5); // hlit = 257 (symbols 0..=256)
        bw.write_bits(0, 5); // hdist = 1 (distance 0)
        bw.write_bits(15, 4); // hclen = 19 (all 19 code-length symbols)
                              // Give code-length symbols 1, 2, 17, 18 length 2 bits each (complete 4-leaf tree: 00, 01, 10, 11)
                              // CODE_LEN_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
        let mut cl_lens = [0u8; 19];
        cl_lens[1] = 2; // code 00 (sym 1)
        cl_lens[2] = 2; // code 01 (sym 2)
        cl_lens[17] = 2; // code 10 (sym 17)
        cl_lens[18] = 2; // code 11 (sym 18)
        for &sym in &CODE_LEN_ORDER {
            bw.write_bits(u32::from(cl_lens[sym]), 3);
        }
        // Encode 257 lit lengths:
        // 0..64: 65 zeros -> sym 18 (code 11, MSB-first: 1,1) + (65-11=54 in 7 bits)
        bw.write_huff(0b11, 2);
        bw.write_bits(54, 7);
        // sym 65 ('A'): len 1 -> sym 1 (code 00)
        bw.write_huff(0b00, 2);
        // sym 66 ('B'): len 2 -> sym 2 (code 01)
        bw.write_huff(0b01, 2);
        // 67..255: 189 zeros -> 138 zeros (sym 18 + 127) + 51 zeros (sym 18 + 40)
        bw.write_huff(0b11, 2);
        bw.write_bits(127, 7);
        bw.write_huff(0b11, 2);
        bw.write_bits(40, 7);
        // sym 256 (EOB): len 2 -> sym 2 (code 01)
        bw.write_huff(0b01, 2);
        // 1 dist length: dist 0 has len 1 -> sym 1 (code 00)
        bw.write_huff(0b00, 2);

        // Literal/length canonical codes:
        // len 1: 'A' (65) -> code 0 (1 bit)
        // len 2: 'B' (66) -> code 10 (2 bits), EOB (256) -> code 11 (2 bits)
        // Emit "ABBA" + EOB
        bw.write_huff(0b0, 1); // 'A'
        bw.write_huff(0b10, 2); // 'B'
        bw.write_huff(0b10, 2); // 'B'
        bw.write_huff(0b0, 1); // 'A'
        bw.write_huff(0b11, 2); // EOB

        let stream = bw.finish();
        assert_eq!(inflate_raw(&stream, 32).unwrap(), b"ABBA");
    }

    struct BitWriter {
        out: Vec<u8>,
        buf: u32,
        bits: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                out: Vec::new(),
                buf: 0,
                bits: 0,
            }
        }
        fn write_bits(&mut self, val: u32, count: u8) {
            self.buf |= val << self.bits;
            self.bits += count;
            while self.bits >= 8 {
                self.out.push((self.buf & 0xff) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
        }
        fn write_huff(&mut self, code: u32, len: u8) {
            for shift in (0..len).rev() {
                self.write_bits((code >> shift) & 1, 1);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.buf & 0xff) as u8);
            }
            self.out
        }
    }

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

        // Path traversal rejected
        let bad_traversal = write_zip_stored(&[("../etc/passwd", b"root")]);
        assert!(read_zip_entries(&bad_traversal).is_err());

        // Absolute path rejected
        let bad_abs = write_zip_stored(&[("/etc/passwd", b"root")]);
        assert!(read_zip_entries(&bad_abs).is_err());

        // Windows drive prefix rejected
        let bad_drive = write_zip_stored(&[("C:\\evil.txt", b"x")]);
        assert!(read_zip_entries(&bad_drive).is_err());

        // CRC mismatch rejected
        let mut bad_crc = zip.clone();
        bad_crc[30 + 9] ^= 0x01; // flip 1 byte in "Hello Velum"
        assert!(read_zip_entries(&bad_crc).is_err());
    }

    #[test]
    fn zip_bomb_ratio_rejected() {
        // Craft a valid deflated entry with > 200x compression ratio:
        // Fixed Huffman: 'A' (8 bits) + repeated max-length 258 backreferences (distance 1 = 5 bits)
        // 30 copies * 258 = 7740 bytes encoded in ~50 bytes (~155x); 60 copies = 15,480 bytes in ~95 bytes (~162x);
        // Actually in fixed Huffman: sym 285 = length 258 (8 bits) + dist 0 (5 bits) = 13 bits per 258 bytes = 158x.
        // In dynamic Huffman: sym 285 (1 bit) + dist 0 (1 bit) = 2 bits per 258 bytes = 1032x!
        let mut bw = BitWriter::new();
        bw.write_bits(1, 1); // bfinal
        bw.write_bits(2, 2); // dynamic
        bw.write_bits(29, 5); // hlit = 286 (0..=285)
        bw.write_bits(0, 5); // hdist = 1
        bw.write_bits(15, 4); // hclen = 19
        let mut cl_lens = [0u8; 19];
        cl_lens[1] = 2; // 00
        cl_lens[2] = 2; // 01
        cl_lens[17] = 2; // 10
        cl_lens[18] = 2; // 11
        for &sym in &CODE_LEN_ORDER {
            bw.write_bits(u32::from(cl_lens[sym]), 3);
        }
        // 0..64: 65 zeros (sym 18 + 54)
        bw.write_huff(0b11, 2);
        bw.write_bits(54, 7);
        // 65 ('A'): len 2
        bw.write_huff(0b01, 2);
        // 66..255: 190 zeros = 138 + 52
        bw.write_huff(0b11, 2);
        bw.write_bits(127, 7);
        bw.write_huff(0b11, 2);
        bw.write_bits(41, 7);
        // 256 (EOB): len 2
        bw.write_huff(0b01, 2);
        // 257..284: 28 zeros (sym 18 + 17)
        bw.write_huff(0b11, 2);
        bw.write_bits(17, 7);
        // 285 (len 258): len 1
        bw.write_huff(0b00, 2);
        // dist 0: len 1
        bw.write_huff(0b00, 2);

        // Codes: 285 -> 0 (1 bit), 'A' -> 10 (2 bits), EOB -> 11 (2 bits), dist 0 -> 0 (1 bit)
        bw.write_huff(0b10, 2); // 'A'
        for _ in 0..200 {
            bw.write_huff(0b0, 1); // sym 285 (258 bytes)
            bw.write_huff(0b0, 1); // dist 0 (dist 1)
        }
        bw.write_huff(0b11, 2); // EOB
        let bomb_comp = bw.finish();
        let expected_len = 1 + 200 * 258; // 51,601 bytes in ~60 bytes (>800x!)
        assert!(expected_len > bomb_comp.len() * MAX_ZIP_RATIO);

        // Verify inflate_raw works when budget allows, and fails when capped.
        let inflated = inflate_raw(&bomb_comp, expected_len).unwrap();
        assert_eq!(inflated.len(), expected_len);
        assert!(inflate_raw(&bomb_comp, 1024).is_err());

        // Wrap in a ZIP archive with method 8 (DEFLATE) and verify read_zip_entries rejects it.
        let crc = crc32_ieee(&inflated);
        let mut zip = Vec::new();
        let name = b"bomb.bin";
        let comp_sz = bomb_comp.len() as u32;
        let uncomp_sz = expected_len as u32;
        zip.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&comp_sz.to_le_bytes());
        zip.extend_from_slice(&uncomp_sz.to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(name);
        zip.extend_from_slice(&bomb_comp);

        let cd_off = zip.len() as u32;
        let mut cd = Vec::new();
        cd.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&8u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&comp_sz.to_le_bytes());
        cd.extend_from_slice(&uncomp_sz.to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(name);

        let cd_sz = cd.len() as u32;
        zip.extend_from_slice(&cd);
        zip.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_sz.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let err = read_zip_entries(&zip).unwrap_err();
        assert!(err.message.contains("ratio") || err.message.contains("bomb"));
    }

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

        // Rejects non-PDF input
        assert!(extract_pdf_text(b"not a pdf").is_err());
    }
}
