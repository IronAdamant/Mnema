//! Pure-`std` Unicode invisibility detection, NFKC normalization, fixpoint casefolding,
//! tombstone canonicalization, and Shannon entropy calculation.
//!
//! Zero external crates, zero `unsafe` code. Imports only `std` and `super::crypto`.

use std::collections::HashMap;

/// Exact 23-range invisible / zero-width / format / bidi / tag / variation-selector / control
/// character predicate.
///
/// Permits `\t` (U+0009), `\n` (U+000A), `\r` (U+000D), and normal printable spaces.
pub fn is_invisible(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        // C0 controls excluding \t (0x09), \n (0x0A), \r (0x0D) (3 ranges)
        0x0000..=0x0008
        | 0x000B..=0x000C
        | 0x000E..=0x001F
        // DEL + C1 controls (1 range)
        | 0x007F..=0x009F
        // 19 Unicode invisible / zero-width / format / bidi / tag / variation-selector ranges
        | 0x00AD
        | 0x034F
        | 0x061C
        | 0x115F..=0x1160
        | 0x17B4..=0x17B5
        | 0x180B..=0x180E
        | 0x200B..=0x200F
        | 0x202A..=0x202E
        | 0x2060..=0x206F
        | 0x2800
        | 0x3164
        | 0xFE00..=0xFE0F
        | 0xFEFF
        | 0xFFA0
        | 0xFFF0..=0xFFF8
        | 0x1BCA0..=0x1BCA3
        | 0x1D173..=0x1D17A
        | 0xE0000..=0xE007F
        | 0xE0100..=0xE01EF
    )
}

/// Remove all characters for which [`is_invisible`] returns `true`.
pub fn strip_invisible(input: &str) -> String {
    input.chars().filter(|&ch| !is_invisible(ch)).collect()
}

/// Pure-`std` Unicode NFKC normalization (compatibility decomposition + canonical ordering +
/// canonical composition).
///
/// Covers fullwidth ASCII (`U+FF01..=U+FF5E`), ideographic/no-break/compat spaces,
/// ligatures (`ﬀ..ﬆ`, `Ĳ`, `Ǆ..ǌ`, `Ǳ..ǳ`, `ſ`), superscripts/subscripts, Roman numerals,
/// vulgar fractions, letterlike symbols, mathematical alphanumeric symbols (`U+1D400..=U+1D7FF`),
/// Hangul syllables, and Latin/Greek/Cyrillic combining mark decomposition & composition
/// (including Turkish `İ` = `I` + `U+0307`).
pub fn nfkc_normalize(input: &str) -> String {
    let mut chars: Vec<char> = Vec::with_capacity(input.len());
    for ch in input.chars() {
        decompose_nfkd(ch, &mut chars);
    }
    canonical_order(&mut chars);
    canonical_compose(&mut chars);
    chars.into_iter().collect()
}

/// Up to 6-iteration fixpoint Unicode casefolding.
///
/// Guarantees idempotent convergence for Turkish `İ` -> `i` (including decomposed `I\u{0307}`),
/// Greek final sigma `ς` -> `σ`, German `ß`/`ẞ` -> `ss`, long s `ſ` -> `s`, and ligatures.
pub fn casefold_fixpoint(input: &str) -> String {
    let mut cur = input.to_string();
    for _ in 0..6 {
        let next = casefold_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn casefold_once(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut iter = input.chars().peekable();
    while let Some(ch) = iter.next() {
        // Fold decomposed Turkish İ (`I\u{0307}` or `i\u{0307}`) directly to `i`.
        if (ch == 'I' || ch == 'i') && iter.peek() == Some(&'\u{0307}') {
            iter.next();
            out.push('i');
            continue;
        }
        match ch {
            '\u{0130}' => out.push('i'),                   // Turkish İ -> i
            '\u{03C2}' => out.push('\u{03C3}'),            // Greek final sigma ς -> σ
            '\u{00DF}' | '\u{1E9E}' => out.push_str("ss"), // German ß / ẞ -> ss
            '\u{017F}' => out.push('s'),                   // Latin small letter long s ſ -> s
            '\u{00B5}' => out.push('\u{03BC}'),            // Micro sign µ -> μ
            '\u{03D0}' => out.push('\u{03B2}'),            // ϐ -> β
            '\u{03D1}' => out.push('\u{03B8}'),            // ϑ -> θ
            '\u{03D5}' => out.push('\u{03C6}'),            // ϕ -> φ
            '\u{03D6}' => out.push('\u{03C0}'),            // ϖ -> π
            '\u{03F0}' => out.push('\u{03BA}'),            // ϰ -> κ
            '\u{03F1}' => out.push('\u{03C1}'),            // ϱ -> ρ
            '\u{03F5}' => out.push('\u{03B5}'),            // ϵ -> ε
            '\u{1E9B}' => out.push('\u{1E61}'),            // ẛ -> ṡ
            '\u{2126}' => out.push('\u{03C9}'),            // Ω -> ω
            '\u{212A}' => out.push('k'),                   // K -> k
            '\u{212B}' => out.push('\u{00E5}'),            // Å -> å
            '\u{FB00}' => out.push_str("ff"),
            '\u{FB01}' => out.push_str("fi"),
            '\u{FB02}' => out.push_str("fl"),
            '\u{FB03}' => out.push_str("ffi"),
            '\u{FB04}' => out.push_str("ffl"),
            '\u{FB05}' | '\u{FB06}' => out.push_str("st"),
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Produce canonical tombstone form: strip invisible chars -> NFKC -> fixpoint casefold
/// -> strip invisible chars -> collapse and trim whitespace.
pub fn tombstone_canonical(input: &str) -> String {
    let stripped = strip_invisible(input);
    let normalized = nfkc_normalize(&stripped);
    let folded = casefold_fixpoint(&normalized);
    let cleaned = strip_invisible(&folded);
    let mut out = String::with_capacity(cleaned.len());
    for (i, token) in cleaned.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(token);
    }
    out
}

/// Compute lowercase hex SHA-256 hash of [`tombstone_canonical`].
pub fn tombstone_hash(input: &str) -> String {
    let canon = tombstone_canonical(input);
    super::crypto::sha256_hex(canon.as_bytes())
}

/// Compute Shannon entropy (bits per Unicode scalar value) of `s`.
pub fn shannon_entropy(s: &str) -> f64 {
    let mut counts: HashMap<char, usize> = HashMap::new();
    let mut total: usize = 0;
    for ch in s.chars() {
        *counts.entry(ch).or_insert(0) += 1;
        total += 1;
    }
    if total == 0 {
        return 0.0;
    }
    let total_f = total as f64;
    let mut entropy = 0.0_f64;
    for &count in counts.values() {
        let p = (count as f64) / total_f;
        entropy -= p * p.log2();
    }
    if entropy <= 0.0 {
        0.0
    } else {
        entropy
    }
}

// ---------------------------------------------------------------------------
// NFKC Compatibility Decomposition, Canonical Ordering, Canonical Composition
// ---------------------------------------------------------------------------

const HANGUL_S_BASE: u32 = 0xAC00;
const HANGUL_L_BASE: u32 = 0x1100;
const HANGUL_V_BASE: u32 = 0x1161;
const HANGUL_T_BASE: u32 = 0x11A7;
const HANGUL_L_COUNT: u32 = 19;
const HANGUL_V_COUNT: u32 = 21;
const HANGUL_T_COUNT: u32 = 28;
const HANGUL_N_COUNT: u32 = HANGUL_V_COUNT * HANGUL_T_COUNT; // 588
const HANGUL_S_COUNT: u32 = HANGUL_L_COUNT * HANGUL_N_COUNT; // 11172

fn decompose_nfkd(ch: char, out: &mut Vec<char>) {
    let cp = ch as u32;

    // Fast path for ASCII
    if cp < 0x80 {
        out.push(ch);
        return;
    }

    // Hangul syllable algorithmic decomposition (Unicode 3.12)
    if (HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT).contains(&cp) {
        let s_idx = cp - HANGUL_S_BASE;
        let l = HANGUL_L_BASE + s_idx / HANGUL_N_COUNT;
        let v = HANGUL_V_BASE + (s_idx % HANGUL_N_COUNT) / HANGUL_T_COUNT;
        let t = HANGUL_T_BASE + s_idx % HANGUL_T_COUNT;
        if let Some(lc) = char::from_u32(l) {
            out.push(lc);
        }
        if let Some(vc) = char::from_u32(v) {
            out.push(vc);
        }
        if t != HANGUL_T_BASE {
            if let Some(tc) = char::from_u32(t) {
                out.push(tc);
            }
        }
        return;
    }

    // Fullwidth ASCII U+FF01..=U+FF5E -> U+0021..=U+007E
    if (0xFF01..=0xFF5E).contains(&cp) {
        if let Some(ascii) = char::from_u32(cp - 0xFEE0) {
            out.push(ascii);
            return;
        }
    }

    // Circled ASCII letters and digits
    if (0x24B6..=0x24CF).contains(&cp) {
        if let Some(c) = char::from_u32(b'A' as u32 + (cp - 0x24B6)) {
            out.push(c);
            return;
        }
    }
    if (0x24D0..=0x24E9).contains(&cp) {
        if let Some(c) = char::from_u32(b'a' as u32 + (cp - 0x24D0)) {
            out.push(c);
            return;
        }
    }
    if (0x2460..=0x2473).contains(&cp) {
        let num = cp - 0x2460 + 1;
        for c in num.to_string().chars() {
            out.push(c);
        }
        return;
    }
    if cp == 0x24EA {
        out.push('0');
        return;
    }
    if (0x249C..=0x24B5).contains(&cp) {
        if let Some(c) = char::from_u32(b'a' as u32 + (cp - 0x249C)) {
            out.push('(');
            out.push(c);
            out.push(')');
            return;
        }
    }

    // Mathematical Alphanumeric Symbols (U+1D400..=U+1D7FF)
    if let Some(mapped) = map_math_alphanumeric(cp) {
        out.push(mapped);
        return;
    }

    // Compatibility string decompositions (spaces, ligatures, super/sub, Roman, fractions, letterlike)
    if let Some(compat) = compat_decomposition(ch) {
        for sub in compat.chars() {
            decompose_nfkd(sub, out);
        }
        return;
    }

    // Canonical single-step decomposition (precomposed Latin/Greek/Cyrillic)
    if let Some((base, comb)) = canonical_decompose_pair(ch) {
        decompose_nfkd(base, out);
        out.push(comb);
        return;
    }

    out.push(ch);
}

fn map_math_alphanumeric(cp: u32) -> Option<char> {
    if !(0x1D400..=0x1D7FF).contains(&cp) {
        return None;
    }
    // Reserved unassigned slots in Mathematical Alphanumeric Symbols block.
    if matches!(
        cp,
        0x1D455
            | 0x1D49D
            | 0x1D4A0
            | 0x1D4A1
            | 0x1D4A3
            | 0x1D4A4
            | 0x1D4A7
            | 0x1D4A8
            | 0x1D4AD
            | 0x1D4BA
            | 0x1D4BC
            | 0x1D4C4
            | 0x1D506
            | 0x1D50B
            | 0x1D50C
            | 0x1D515
            | 0x1D51D
            | 0x1D53A
            | 0x1D53F
            | 0x1D545
            | 0x1D547
            | 0x1D548
            | 0x1D549
            | 0x1D551
    ) {
        return None;
    }
    // 13 Latin alphabet styles: each occupies 52 slots (26 uppercase + 26 lowercase) from 0x1D400..=0x1D6A3.
    if (0x1D400..=0x1D6A3).contains(&cp) {
        let offset = (cp - 0x1D400) % 52;
        return if offset < 26 {
            char::from_u32(b'A' as u32 + offset)
        } else {
            char::from_u32(b'a' as u32 + (offset - 26))
        };
    }
    // 5 Mathematical digit styles: 10 digits each from 0x1D7CE..=0x1D7FF.
    if (0x1D7CE..=0x1D7FF).contains(&cp) {
        let offset = (cp - 0x1D7CE) % 10;
        return char::from_u32(b'0' as u32 + offset);
    }
    None
}

fn compat_decomposition(ch: char) -> Option<&'static str> {
    match ch {
        // Spaces
        '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => Some(" "),
        // Fullwidth currency & punctuation
        '\u{FFE0}' => Some("\u{00A2}"),
        '\u{FFE1}' => Some("\u{00A3}"),
        '\u{FFE2}' => Some("\u{00AC}"),
        '\u{FFE3}' => Some("\u{00AF}"),
        '\u{FFE4}' => Some("\u{00A6}"),
        '\u{FFE5}' => Some("\u{00A5}"),
        '\u{FFE6}' => Some("\u{20A9}"),
        // Ligatures & compatibility Latin
        '\u{0132}' => Some("IJ"),
        '\u{0133}' => Some("ij"),
        '\u{017F}' => Some("s"),
        '\u{01C4}' => Some("D\u{017D}"),
        '\u{01C5}' => Some("D\u{017E}"),
        '\u{01C6}' => Some("d\u{017E}"),
        '\u{01C7}' => Some("LJ"),
        '\u{01C8}' => Some("Lj"),
        '\u{01C9}' => Some("lj"),
        '\u{01CA}' => Some("NJ"),
        '\u{01CB}' => Some("Nj"),
        '\u{01CC}' => Some("nj"),
        '\u{01F1}' => Some("DZ"),
        '\u{01F2}' => Some("Dz"),
        '\u{01F3}' => Some("dz"),
        '\u{FB00}' => Some("ff"),
        '\u{FB01}' => Some("fi"),
        '\u{FB02}' => Some("fl"),
        '\u{FB03}' => Some("ffi"),
        '\u{FB04}' => Some("ffl"),
        '\u{FB05}' | '\u{FB06}' => Some("st"),
        // Superscripts & ordinals
        '\u{00AA}' => Some("a"),
        '\u{00BA}' => Some("o"),
        '\u{00B2}' => Some("2"),
        '\u{00B3}' => Some("3"),
        '\u{00B9}' => Some("1"),
        '\u{2070}' => Some("0"),
        '\u{2071}' => Some("i"),
        '\u{2074}' => Some("4"),
        '\u{2075}' => Some("5"),
        '\u{2076}' => Some("6"),
        '\u{2077}' => Some("7"),
        '\u{2078}' => Some("8"),
        '\u{2079}' => Some("9"),
        '\u{207A}' => Some("+"),
        '\u{207B}' => Some("\u{2212}"),
        '\u{207C}' => Some("="),
        '\u{207D}' => Some("("),
        '\u{207E}' => Some(")"),
        '\u{207F}' => Some("n"),
        // Subscripts
        '\u{2080}' => Some("0"),
        '\u{2081}' => Some("1"),
        '\u{2082}' => Some("2"),
        '\u{2083}' => Some("3"),
        '\u{2084}' => Some("4"),
        '\u{2085}' => Some("5"),
        '\u{2086}' => Some("6"),
        '\u{2087}' => Some("7"),
        '\u{2088}' => Some("8"),
        '\u{2089}' => Some("9"),
        '\u{208A}' => Some("+"),
        '\u{208B}' => Some("\u{2212}"),
        '\u{208C}' => Some("="),
        '\u{208D}' => Some("("),
        '\u{208E}' => Some(")"),
        '\u{2090}' => Some("a"),
        '\u{2091}' => Some("e"),
        '\u{2092}' => Some("o"),
        '\u{2093}' => Some("x"),
        '\u{2094}' => Some("\u{0259}"),
        '\u{2095}' => Some("h"),
        '\u{2096}' => Some("k"),
        '\u{2097}' => Some("l"),
        '\u{2098}' => Some("m"),
        '\u{2099}' => Some("n"),
        '\u{209A}' => Some("p"),
        '\u{209B}' => Some("s"),
        '\u{209C}' => Some("t"),
        // Roman numerals (uppercase & lowercase)
        '\u{2160}' => Some("I"),
        '\u{2161}' => Some("II"),
        '\u{2162}' => Some("III"),
        '\u{2163}' => Some("IV"),
        '\u{2164}' => Some("V"),
        '\u{2165}' => Some("VI"),
        '\u{2166}' => Some("VII"),
        '\u{2167}' => Some("VIII"),
        '\u{2168}' => Some("IX"),
        '\u{2169}' => Some("X"),
        '\u{216A}' => Some("XI"),
        '\u{216B}' => Some("XII"),
        '\u{216C}' => Some("L"),
        '\u{216D}' => Some("C"),
        '\u{216E}' => Some("D"),
        '\u{216F}' => Some("M"),
        '\u{2170}' => Some("i"),
        '\u{2171}' => Some("ii"),
        '\u{2172}' => Some("iii"),
        '\u{2173}' => Some("iv"),
        '\u{2174}' => Some("v"),
        '\u{2175}' => Some("vi"),
        '\u{2176}' => Some("vii"),
        '\u{2177}' => Some("viii"),
        '\u{2178}' => Some("ix"),
        '\u{2179}' => Some("x"),
        '\u{217A}' => Some("xi"),
        '\u{217B}' => Some("xii"),
        '\u{217C}' => Some("l"),
        '\u{217D}' => Some("c"),
        '\u{217E}' => Some("d"),
        '\u{217F}' => Some("m"),
        // Vulgar fractions (Unicode NFKC uses U+2044 FRACTION SLASH)
        '\u{00BC}' => Some("1\u{2044}4"),
        '\u{00BD}' => Some("1\u{2044}2"),
        '\u{00BE}' => Some("3\u{2044}4"),
        '\u{2150}' => Some("1\u{2044}7"),
        '\u{2151}' => Some("1\u{2044}9"),
        '\u{2152}' => Some("1\u{2044}10"),
        '\u{2153}' => Some("1\u{2044}3"),
        '\u{2154}' => Some("2\u{2044}3"),
        '\u{2155}' => Some("1\u{2044}5"),
        '\u{2156}' => Some("2\u{2044}5"),
        '\u{2157}' => Some("3\u{2044}5"),
        '\u{2158}' => Some("4\u{2044}5"),
        '\u{2159}' => Some("1\u{2044}6"),
        '\u{215A}' => Some("5\u{2044}6"),
        '\u{215B}' => Some("1\u{2044}8"),
        '\u{215C}' => Some("3\u{2044}8"),
        '\u{215D}' => Some("5\u{2044}8"),
        '\u{215E}' => Some("7\u{2044}8"),
        '\u{2189}' => Some("0\u{2044}3"),
        // Letterlike & punctuation compatibility
        '\u{00B5}' => Some("\u{03BC}"),
        '\u{2024}' => Some("."),
        '\u{2025}' => Some(".."),
        '\u{2026}' => Some("..."),
        '\u{203C}' => Some("!!"),
        '\u{2047}' => Some("??"),
        '\u{2048}' => Some("?!"),
        '\u{2049}' => Some("!?"),
        '\u{2102}' | '\u{212D}' => Some("C"),
        '\u{210A}' => Some("g"),
        '\u{210B}' | '\u{210C}' | '\u{210D}' => Some("H"),
        '\u{210E}' => Some("h"),
        '\u{2110}' | '\u{2111}' => Some("I"),
        '\u{2112}' => Some("L"),
        '\u{2113}' => Some("l"),
        '\u{2115}' => Some("N"),
        '\u{2116}' => Some("No"),
        '\u{2119}' => Some("P"),
        '\u{211A}' => Some("Q"),
        '\u{211B}' | '\u{211C}' | '\u{211D}' => Some("R"),
        '\u{2122}' => Some("TM"),
        '\u{2124}' => Some("Z"),
        '\u{2126}' => Some("\u{03A9}"),
        '\u{212A}' => Some("K"),
        '\u{212B}' => Some("\u{00C5}"),
        '\u{212C}' => Some("B"),
        '\u{212F}' => Some("e"),
        '\u{2130}' => Some("E"),
        '\u{2131}' => Some("F"),
        '\u{2133}' => Some("M"),
        '\u{2134}' => Some("o"),
        '\u{2139}' => Some("i"),
        _ => None,
    }
}

/// Canonical decomposition / composition pairs `(precomposed, base, combining)`.
const CANONICAL_PAIRS: &[(char, char, char)] = &[
    // Grave U+0300
    ('\u{00C0}', 'A', '\u{0300}'),
    ('\u{00C8}', 'E', '\u{0300}'),
    ('\u{00CC}', 'I', '\u{0300}'),
    ('\u{00D2}', 'O', '\u{0300}'),
    ('\u{00D9}', 'U', '\u{0300}'),
    ('\u{00E0}', 'a', '\u{0300}'),
    ('\u{00E8}', 'e', '\u{0300}'),
    ('\u{00EC}', 'i', '\u{0300}'),
    ('\u{00F2}', 'o', '\u{0300}'),
    ('\u{00F9}', 'u', '\u{0300}'),
    ('\u{01F8}', 'N', '\u{0300}'),
    ('\u{01F9}', 'n', '\u{0300}'),
    // Acute U+0301
    ('\u{00C1}', 'A', '\u{0301}'),
    ('\u{00C9}', 'E', '\u{0301}'),
    ('\u{00CD}', 'I', '\u{0301}'),
    ('\u{00D3}', 'O', '\u{0301}'),
    ('\u{00DA}', 'U', '\u{0301}'),
    ('\u{00DD}', 'Y', '\u{0301}'),
    ('\u{00E1}', 'a', '\u{0301}'),
    ('\u{00E9}', 'e', '\u{0301}'),
    ('\u{00ED}', 'i', '\u{0301}'),
    ('\u{00F3}', 'o', '\u{0301}'),
    ('\u{00FA}', 'u', '\u{0301}'),
    ('\u{00FD}', 'y', '\u{0301}'),
    ('\u{0106}', 'C', '\u{0301}'),
    ('\u{0107}', 'c', '\u{0301}'),
    ('\u{0139}', 'L', '\u{0301}'),
    ('\u{013A}', 'l', '\u{0301}'),
    ('\u{0143}', 'N', '\u{0301}'),
    ('\u{0144}', 'n', '\u{0301}'),
    ('\u{0154}', 'R', '\u{0301}'),
    ('\u{0155}', 'r', '\u{0301}'),
    ('\u{015A}', 'S', '\u{0301}'),
    ('\u{015B}', 's', '\u{0301}'),
    ('\u{0179}', 'Z', '\u{0301}'),
    ('\u{017A}', 'z', '\u{0301}'),
    ('\u{1E08}', '\u{00C7}', '\u{0301}'), // Ḉ = Ç + acute
    ('\u{1E09}', '\u{00E7}', '\u{0301}'), // ḉ = ç + acute
    // Circumflex U+0302
    ('\u{00C2}', 'A', '\u{0302}'),
    ('\u{00CA}', 'E', '\u{0302}'),
    ('\u{00CE}', 'I', '\u{0302}'),
    ('\u{00D4}', 'O', '\u{0302}'),
    ('\u{00DB}', 'U', '\u{0302}'),
    ('\u{00E2}', 'a', '\u{0302}'),
    ('\u{00EA}', 'e', '\u{0302}'),
    ('\u{00EE}', 'i', '\u{0302}'),
    ('\u{00F4}', 'o', '\u{0302}'),
    ('\u{00FB}', 'u', '\u{0302}'),
    ('\u{0108}', 'C', '\u{0302}'),
    ('\u{0109}', 'c', '\u{0302}'),
    ('\u{011C}', 'G', '\u{0302}'),
    ('\u{011D}', 'g', '\u{0302}'),
    ('\u{0124}', 'H', '\u{0302}'),
    ('\u{0125}', 'h', '\u{0302}'),
    ('\u{0134}', 'J', '\u{0302}'),
    ('\u{0135}', 'j', '\u{0302}'),
    ('\u{015C}', 'S', '\u{0302}'),
    ('\u{015D}', 's', '\u{0302}'),
    ('\u{0174}', 'W', '\u{0302}'),
    ('\u{0175}', 'w', '\u{0302}'),
    ('\u{0176}', 'Y', '\u{0302}'),
    ('\u{0177}', 'y', '\u{0302}'),
    // Tilde U+0303
    ('\u{00C3}', 'A', '\u{0303}'),
    ('\u{00D1}', 'N', '\u{0303}'),
    ('\u{00D5}', 'O', '\u{0303}'),
    ('\u{00E3}', 'a', '\u{0303}'),
    ('\u{00F1}', 'n', '\u{0303}'),
    ('\u{00F5}', 'o', '\u{0303}'),
    ('\u{0128}', 'I', '\u{0303}'),
    ('\u{0129}', 'i', '\u{0303}'),
    ('\u{0168}', 'U', '\u{0303}'),
    ('\u{0169}', 'u', '\u{0303}'),
    // Macron U+0304
    ('\u{0100}', 'A', '\u{0304}'),
    ('\u{0101}', 'a', '\u{0304}'),
    ('\u{0112}', 'E', '\u{0304}'),
    ('\u{0113}', 'e', '\u{0304}'),
    ('\u{012A}', 'I', '\u{0304}'),
    ('\u{012B}', 'i', '\u{0304}'),
    ('\u{014C}', 'O', '\u{0304}'),
    ('\u{014D}', 'o', '\u{0304}'),
    ('\u{016A}', 'U', '\u{0304}'),
    ('\u{016B}', 'u', '\u{0304}'),
    // Breve U+0306
    ('\u{0102}', 'A', '\u{0306}'),
    ('\u{0103}', 'a', '\u{0306}'),
    ('\u{0114}', 'E', '\u{0306}'),
    ('\u{0115}', 'e', '\u{0306}'),
    ('\u{011E}', 'G', '\u{0306}'),
    ('\u{011F}', 'g', '\u{0306}'),
    ('\u{012C}', 'I', '\u{0306}'),
    ('\u{012D}', 'i', '\u{0306}'),
    ('\u{014E}', 'O', '\u{0306}'),
    ('\u{014F}', 'o', '\u{0306}'),
    ('\u{016C}', 'U', '\u{0306}'),
    ('\u{016D}', 'u', '\u{0306}'),
    // Dot Above U+0307 (including Turkish İ!)
    ('\u{010A}', 'C', '\u{0307}'),
    ('\u{010B}', 'c', '\u{0307}'),
    ('\u{0116}', 'E', '\u{0307}'),
    ('\u{0117}', 'e', '\u{0307}'),
    ('\u{0120}', 'G', '\u{0307}'),
    ('\u{0121}', 'g', '\u{0307}'),
    ('\u{0130}', 'I', '\u{0307}'), // Turkish İ
    ('\u{017B}', 'Z', '\u{0307}'),
    ('\u{017C}', 'z', '\u{0307}'),
    ('\u{1E60}', 'S', '\u{0307}'),
    ('\u{1E61}', 's', '\u{0307}'),
    // Diaeresis U+0308
    ('\u{00C4}', 'A', '\u{0308}'),
    ('\u{00CB}', 'E', '\u{0308}'),
    ('\u{00CF}', 'I', '\u{0308}'),
    ('\u{00D6}', 'O', '\u{0308}'),
    ('\u{00DC}', 'U', '\u{0308}'),
    ('\u{00E4}', 'a', '\u{0308}'),
    ('\u{00EB}', 'e', '\u{0308}'),
    ('\u{00EF}', 'i', '\u{0308}'),
    ('\u{00F6}', 'o', '\u{0308}'),
    ('\u{00FC}', 'u', '\u{0308}'),
    ('\u{00FF}', 'y', '\u{0308}'),
    ('\u{0178}', 'Y', '\u{0308}'),
    // Ring Above U+030A
    ('\u{00C5}', 'A', '\u{030A}'),
    ('\u{00E5}', 'a', '\u{030A}'),
    ('\u{016E}', 'U', '\u{030A}'),
    ('\u{016F}', 'u', '\u{030A}'),
    // Double Acute U+030B
    ('\u{0150}', 'O', '\u{030B}'),
    ('\u{0151}', 'o', '\u{030B}'),
    ('\u{0170}', 'U', '\u{030B}'),
    ('\u{0171}', 'u', '\u{030B}'),
    // Caron U+030C
    ('\u{010C}', 'C', '\u{030C}'),
    ('\u{010D}', 'c', '\u{030C}'),
    ('\u{010E}', 'D', '\u{030C}'),
    ('\u{010F}', 'd', '\u{030C}'),
    ('\u{011A}', 'E', '\u{030C}'),
    ('\u{011B}', 'e', '\u{030C}'),
    ('\u{0147}', 'N', '\u{030C}'),
    ('\u{0148}', 'n', '\u{030C}'),
    ('\u{0158}', 'R', '\u{030C}'),
    ('\u{0159}', 'r', '\u{030C}'),
    ('\u{0160}', 'S', '\u{030C}'),
    ('\u{0161}', 's', '\u{030C}'),
    ('\u{0164}', 'T', '\u{030C}'),
    ('\u{0165}', 't', '\u{030C}'),
    ('\u{017D}', 'Z', '\u{030C}'),
    ('\u{017E}', 'z', '\u{030C}'),
    // Cedilla U+0327
    ('\u{00C7}', 'C', '\u{0327}'),
    ('\u{00E7}', 'c', '\u{0327}'),
    ('\u{0122}', 'G', '\u{0327}'),
    ('\u{0123}', 'g', '\u{0327}'),
    ('\u{0136}', 'K', '\u{0327}'),
    ('\u{0137}', 'k', '\u{0327}'),
    ('\u{013B}', 'L', '\u{0327}'),
    ('\u{013C}', 'l', '\u{0327}'),
    ('\u{0145}', 'N', '\u{0327}'),
    ('\u{0146}', 'n', '\u{0327}'),
    ('\u{0156}', 'R', '\u{0327}'),
    ('\u{0157}', 'r', '\u{0327}'),
    ('\u{015E}', 'S', '\u{0327}'),
    ('\u{015F}', 's', '\u{0327}'),
    ('\u{0162}', 'T', '\u{0327}'),
    ('\u{0163}', 't', '\u{0327}'),
    // Ogonek U+0328
    ('\u{0104}', 'A', '\u{0328}'),
    ('\u{0105}', 'a', '\u{0328}'),
    ('\u{0118}', 'E', '\u{0328}'),
    ('\u{0119}', 'e', '\u{0328}'),
    ('\u{012E}', 'I', '\u{0328}'),
    ('\u{012F}', 'i', '\u{0328}'),
    ('\u{0172}', 'U', '\u{0328}'),
    ('\u{0173}', 'u', '\u{0328}'),
    // Common Greek & Cyrillic precomposed
    ('\u{0386}', '\u{0391}', '\u{0301}'),
    ('\u{0388}', '\u{0395}', '\u{0301}'),
    ('\u{0389}', '\u{0397}', '\u{0301}'),
    ('\u{038A}', '\u{0399}', '\u{0301}'),
    ('\u{038C}', '\u{039F}', '\u{0301}'),
    ('\u{038E}', '\u{03A5}', '\u{0301}'),
    ('\u{038F}', '\u{03A9}', '\u{0301}'),
    ('\u{03AC}', '\u{03B1}', '\u{0301}'),
    ('\u{03AD}', '\u{03B5}', '\u{0301}'),
    ('\u{03AE}', '\u{03B7}', '\u{0301}'),
    ('\u{03AF}', '\u{03B9}', '\u{0301}'),
    ('\u{03CC}', '\u{03BF}', '\u{0301}'),
    ('\u{03CD}', '\u{03C5}', '\u{0301}'),
    ('\u{03CE}', '\u{03C9}', '\u{0301}'),
    ('\u{0401}', '\u{0415}', '\u{0308}'),
    ('\u{0451}', '\u{0435}', '\u{0308}'),
    ('\u{0419}', '\u{0418}', '\u{0306}'),
    ('\u{0439}', '\u{0438}', '\u{0306}'),
];

fn canonical_decompose_pair(ch: char) -> Option<(char, char)> {
    for &(pre, base, comb) in CANONICAL_PAIRS {
        if pre == ch {
            return Some((base, comb));
        }
    }
    None
}

fn canonical_compose_pair(base: char, comb: char) -> Option<char> {
    // Hangul L + V -> LV
    let b = base as u32;
    let c = comb as u32;
    if (HANGUL_L_BASE..HANGUL_L_BASE + HANGUL_L_COUNT).contains(&b)
        && (HANGUL_V_BASE..HANGUL_V_BASE + HANGUL_V_COUNT).contains(&c)
    {
        let l_idx = b - HANGUL_L_BASE;
        let v_idx = c - HANGUL_V_BASE;
        return char::from_u32(HANGUL_S_BASE + (l_idx * HANGUL_V_COUNT + v_idx) * HANGUL_T_COUNT);
    }
    // Hangul LV + T -> LVT
    if (HANGUL_S_BASE..HANGUL_S_BASE + HANGUL_S_COUNT).contains(&b)
        && (b - HANGUL_S_BASE) % HANGUL_T_COUNT == 0
        && (HANGUL_T_BASE + 1..HANGUL_T_BASE + HANGUL_T_COUNT).contains(&c)
    {
        return char::from_u32(b + (c - HANGUL_T_BASE));
    }

    for &(pre, p_base, p_comb) in CANONICAL_PAIRS {
        if p_base == base && p_comb == comb {
            return Some(pre);
        }
    }
    None
}

fn combining_class(ch: char) -> u8 {
    match ch as u32 {
        // Above marks (CCC 230)
        0x0300..=0x0314 | 0x033D..=0x0344 | 0x0346 | 0x034A..=0x034C => 230,
        // Below marks (CCC 220)
        0x0316..=0x0319 | 0x031C..=0x0320 | 0x0323..=0x0326 | 0x0329..=0x0333 => 220,
        // Attached below (cedilla, ogonek: CCC 202)
        0x0321..=0x0322 | 0x0327..=0x0328 => 202,
        // Overlay (CCC 1)
        0x0334..=0x0338 => 1,
        // Iota subscript (CCC 240)
        0x0345 => 240,
        _ => 0,
    }
}

fn canonical_order(chars: &mut [char]) {
    let mut i = 0;
    while i < chars.len() {
        if combining_class(chars[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && combining_class(chars[i]) != 0 {
            i += 1;
        }
        // Stable insertion sort on the combining mark run by CCC.
        for j in (start + 1)..i {
            let mut k = j;
            while k > start && combining_class(chars[k - 1]) > combining_class(chars[k]) {
                chars.swap(k - 1, k);
                k -= 1;
            }
        }
    }
}

fn canonical_compose(chars: &mut Vec<char>) {
    if chars.len() < 2 {
        return;
    }
    let mut starter_idx: Option<usize> = None;
    let mut last_ccc: u8 = 0;
    let mut write_idx: usize = 0;

    for read_idx in 0..chars.len() {
        let ch = chars[read_idx];
        let ccc = combining_class(ch);
        if let Some(s_idx) = starter_idx {
            let blocked = last_ccc != 0 && last_ccc >= ccc;
            if !blocked {
                if let Some(composed) = canonical_compose_pair(chars[s_idx], ch) {
                    chars[s_idx] = composed;
                    continue;
                }
            }
        }
        if ccc == 0 {
            starter_idx = Some(write_idx);
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        chars[write_idx] = ch;
        write_idx += 1;
    }
    chars.truncate(write_idx);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invisible_predicate_covers_all_23_ranges_and_keeps_whitespace() {
        // Keep \t, \n, \r, space, normal ASCII/Unicode
        for ok in ['\t', '\n', '\r', ' ', 'A', 'z', 'é', '中'] {
            assert!(!is_invisible(ok), "expected visible for {ok:?}");
        }
        // Representative code points from every single one of the 23 ranges
        let invisible_samples = [
            '\u{0000}',
            '\u{0008}',
            '\u{000B}',
            '\u{000C}',
            '\u{000E}',
            '\u{001F}',
            '\u{007F}',
            '\u{009F}',
            '\u{00AD}',
            '\u{034F}',
            '\u{061C}',
            '\u{115F}',
            '\u{1160}',
            '\u{17B4}',
            '\u{17B5}',
            '\u{180B}',
            '\u{180E}',
            '\u{200B}',
            '\u{200F}',
            '\u{202A}',
            '\u{202E}',
            '\u{2060}',
            '\u{206F}',
            '\u{2800}',
            '\u{3164}',
            '\u{FE00}',
            '\u{FE0F}',
            '\u{FEFF}',
            '\u{FFA0}',
            '\u{FFF0}',
            '\u{FFF8}',
            '\u{1BCA0}',
            '\u{1BCA3}',
            '\u{1D173}',
            '\u{1D17A}',
            '\u{E0000}',
            '\u{E007F}',
            '\u{E0100}',
            '\u{E01EF}',
        ];
        for ch in invisible_samples {
            assert!(
                is_invisible(ch),
                "expected invisible for U+{:04X}",
                ch as u32
            );
        }
        assert_eq!(
            strip_invisible("he\u{200B}ll\u{202E}o\u{FEFF}\t\nworld\u{E0001}"),
            "hello\t\nworld"
        );
    }

    #[test]
    fn nfkc_normalizes_fullwidth_ligatures_math_fractions_and_combining() {
        // Fullwidth ASCII + ideographic space + NBSP
        assert_eq!(nfkc_normalize("ＡＢＣ\u{3000}１２３\u{00A0}!"), "ABC 123 !");
        // Ligatures
        assert_eq!(nfkc_normalize("ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ"), "ff fi fl ffi ffl st st");
        // Superscripts & subscripts
        assert_eq!(nfkc_normalize("x² + H₂O + 10³"), "x2 + H2O + 103");
        // Roman numerals & fractions
        assert_eq!(nfkc_normalize("Ⅳ ⅻ ½ ¾"), "IV xii 1\u{2044}2 3\u{2044}4");
        // Math alphanumeric bold / italic / monospace / digits
        assert_eq!(
            nfkc_normalize("\u{1D400}\u{1D41B}\u{1D436}\u{1D673}\u{1D7CE}\u{1D7D7}"),
            "AbCD09"
        );
        // Combining composition + canonical ordering + Turkish İ
        assert_eq!(nfkc_normalize("e\u{0301}"), "\u{00E9}");
        assert_eq!(nfkc_normalize("I\u{0307}"), "\u{0130}");
        assert_eq!(nfkc_normalize("c\u{0301}\u{0327}"), "\u{1E09}");
        assert_eq!(nfkc_normalize("\u{212B}"), "\u{00C5}");
        assert_eq!(nfkc_normalize("A\u{030A}"), "\u{00C5}");
    }

    #[test]
    fn casefold_fixpoint_handles_turkish_greek_german() {
        assert_eq!(casefold_fixpoint("İSTANBUL"), "istanbul");
        assert_eq!(casefold_fixpoint("I\u{0307}STANBUL"), "istanbul");
        assert_eq!(casefold_fixpoint("ΟΔΥΣΣΕΥΣ"), "οδυσσευσ");
        assert_eq!(casefold_fixpoint("οδυσσευς"), "οδυσσευσ");
        assert_eq!(casefold_fixpoint("Straße"), "strasse");
        assert_eq!(casefold_fixpoint("STRAẞE"), "strasse");
        // Fixpoint idempotence
        let once = casefold_fixpoint("İßςΣﬁ");
        assert_eq!(once, "issσσfi");
        assert_eq!(casefold_fixpoint(&once), once);
    }

    #[test]
    fn tombstone_canonical_and_hash_collapse_homoglyphs() {
        let a = tombstone_canonical("  Ｆｏｏ\u{200B}  Ｂａｒ  İ\u{FEFF}ßς ");
        let b = tombstone_canonical("foo bar issσ");
        assert_eq!(a, "foo bar issσ");
        assert_eq!(a, b);
        assert_eq!(
            tombstone_hash("  Ｆｏｏ\u{200B}  Ｂａｒ  İ\u{FEFF}ßς "),
            tombstone_hash("foo bar issσ")
        );
        assert_eq!(tombstone_hash("test").len(), 64);
    }

    #[test]
    fn shannon_entropy_values() {
        assert_eq!(shannon_entropy(""), 0.0);
        assert_eq!(shannon_entropy("aaaaaaaa"), 0.0);
        assert!((shannon_entropy("ab") - 1.0).abs() < 1e-12);
        assert!((shannon_entropy("abcd") - 2.0).abs() < 1e-12);
        assert!((shannon_entropy("0123456789abcdef") - 4.0).abs() < 1e-12);
    }
}
