//! Pure-`std` RFC 1951 DEFLATE inflate, RFC 1950 zlib inflate, and stored DEFLATE writer.
//!
//! Re-exports ZIP (`deflate_zip`), XML/DOCX/XLSX (`deflate_ooxml`), and PDF (`deflate_pdf`)
//! extractors under the `velum_core::deflate` path.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

pub use super::deflate_ooxml::{extract_docx_text, extract_xlsx_text, extract_xml_text};
pub use super::deflate_pdf::extract_pdf_text;
pub use super::deflate_zip::{read_zip_entries, write_zip_stored, ZipEntry};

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
    pub(super) fn new(message: impl Into<String>) -> Self {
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

pub(super) fn adler32(data: &[u8]) -> u32 {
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
