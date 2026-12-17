//! Pure-`std` Unicode invisibility detection, NFKC subset normalization,
//! fixpoint casefolding, tombstone canonicalization, and Shannon entropy.
//!
//! Zero external crates, zero `unsafe` code. Imports only `std`, `super::crypto`,
//! and `super::unicode_nfkc`.
//!
//! - [`is_invisible`]: built from Unicode 15.1.0 `DerivedCoreProperties.txt`
//!   (`Default_Ignorable_Code_Point`) plus `General_Category=Cf`, C0/DEL/C1
//!   controls (excluding `\t`, `\n`, `\r`), Braille Pattern Blank (`U+2800`),
//!   and the full Egyptian Hieroglyph Format Controls block (`U+13430..=U+1345F`).
//! - [`nfkc_normalize`]: re-exported from [`super::unicode_nfkc`]. Covers
//!   Hangul syllables, fullwidth ASCII/punctuation, compatibility spaces,
//!   circled/parenthesised ASCII, mathematical alphanumeric Latin letters and
//!   digits, Latin ligatures, superscripts/subscripts, Roman numerals, vulgar
//!   fractions, selected letterlike symbols, and common precomposed
//!   Latin/Greek/Cyrillic pairs. Does **not** fold halfwidth katakana, squared
//!   CJK units (such as `㎏`), CJK compatibility ideographs, Arabic ligatures,
//!   mathematical Greek, or scripts outside Latin, Greek, Cyrillic, and Hangul.

use std::cmp::Ordering;
use std::collections::HashMap;

pub use super::unicode_nfkc::nfkc_normalize;

/// Sorted, merged inclusive code-point ranges classified as invisible.
///
/// Derived from **Unicode 15.1.0**:
/// - `DerivedCoreProperties.txt`: every `Default_Ignorable_Code_Point` (4,174 code points)
/// - `UnicodeData.txt`: every `General_Category=Cf` format control (170 code points)
/// - `General_Category=Cc` controls except `\t` (`0x09`), `\n` (`0x0A`), and `\r` (`0x0D`)
/// - `U+2800` (Braille Pattern Blank)
/// - Full Egyptian Hieroglyph Format Controls block (`U+13430..=U+1345F`)
const INVISIBLE_RANGES: &[(u32, u32)] = &[
    (0x0000, 0x0008),   // C0 controls before \t (Cc)
    (0x000B, 0x000C),   // VT, FF (Cc)
    (0x000E, 0x001F),   // C0 controls after \r (Cc)
    (0x007F, 0x009F),   // DEL + C1 controls (Cc)
    (0x00AD, 0x00AD),   // Soft hyphen (Cf, Default_Ignorable)
    (0x034F, 0x034F),   // Combining grapheme joiner (Default_Ignorable)
    (0x0600, 0x0605),   // Arabic number signs (Cf)
    (0x061C, 0x061C),   // Arabic letter mark (Cf, Default_Ignorable)
    (0x06DD, 0x06DD),   // Arabic end of ayah (Cf)
    (0x070F, 0x070F),   // Syriac abbreviation mark (Cf)
    (0x0890, 0x0891),   // Arabic pound/piastre marks above (Cf)
    (0x08E2, 0x08E2),   // Arabic disputed end of ayah (Cf)
    (0x115F, 0x1160),   // Hangul choseong/jungseong fillers (Default_Ignorable)
    (0x17B4, 0x17B5),   // Khmer vowel inherent aq/aa (Default_Ignorable)
    (0x180B, 0x180F), // Mongolian free variation selectors 1..4 (Default_Ignorable) + vowel separator (Cf)
    (0x200B, 0x200F), // Zero-width spaces/joiners and LRM/RLM (Cf, Default_Ignorable)
    (0x202A, 0x202E), // Bidi embedding and override controls (Cf, Default_Ignorable)
    (0x2060, 0x206F), // Word joiner, invisible math ops, bidi isolates, deprecated formats (Cf + 0x2065 Default_Ignorable)
    (0x2800, 0x2800), // Braille pattern blank
    (0x3164, 0x3164), // Hangul filler (Default_Ignorable)
    (0xFE00, 0xFE0F), // Variation selectors 1..16 (Default_Ignorable)
    (0xFEFF, 0xFEFF), // Byte order mark / zero-width no-break space (Cf, Default_Ignorable)
    (0xFFA0, 0xFFA0), // Halfwidth Hangul filler (Default_Ignorable)
    (0xFFF0, 0xFFFB), // Unassigned default-ignorable (FFF0..FFF8) + interlinear annotation format controls (FFF9..FFFB, Cf)
    (0x110BD, 0x110BD), // Kaithi number sign (Cf)
    (0x110CD, 0x110CD), // Kaithi number sign above (Cf)
    (0x13430, 0x1345F), // Egyptian hieroglyph format controls block (13430..1343F Cf + block remainder)
    (0x1BCA0, 0x1BCA3), // Shorthand format controls (Cf, Default_Ignorable)
    (0x1D173, 0x1D17A), // Musical symbol format controls (Cf, Default_Ignorable)
    (0xE0000, 0xE0FFF), // Plane 14 tags (Cf), variation selectors supplement, and unassigned Default_Ignorable block
];

/// Return `true` if `ch` is an invisible, format (`Cf`), default-ignorable, or
/// disallowed control character (Unicode 15.1.0).
///
/// Permits `\t` (`U+0009`), `\n` (`U+000A`), `\r` (`U+000D`), and normal
/// printable characters.
pub fn is_invisible(ch: char) -> bool {
    let cp = ch as u32;
    if (0x20..0x7F).contains(&cp) {
        return false;
    }
    INVISIBLE_RANGES
        .binary_search_by(|&(start, end)| {
            if cp < start {
                Ordering::Greater
            } else if cp > end {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// Remove all characters for which [`is_invisible`] returns `true`.
pub fn strip_invisible(input: &str) -> String {
    input.chars().filter(|&ch| !is_invisible(ch)).collect()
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

/// Produce canonical tombstone form: strip invisible chars -> NFKC subset ->
/// fixpoint casefold -> strip invisible chars -> collapse and trim whitespace.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invisible_ranges_table_is_sorted_and_merged() {
        for &(start, end) in INVISIBLE_RANGES {
            assert!(start <= end, "inverted range {start:#X}..={end:#X}");
        }
        for pair in INVISIBLE_RANGES.windows(2) {
            let (_, prev_end) = pair[0];
            let (next_start, _) = pair[1];
            assert!(
                prev_end + 1 < next_start,
                "ranges must be strictly sorted and merged: {prev_end:#X} vs {next_start:#X}"
            );
        }
    }

    #[test]
    fn invisible_predicate_covers_unicode_15_1_ranges_and_keeps_whitespace() {
        // Keep \t, \n, \r, space, normal ASCII/Unicode.
        for ok in ['\t', '\n', '\r', ' ', 'A', 'z', 'é', '中'] {
            assert!(!is_invisible(ok), "expected visible for {ok:?}");
        }
        // Representative endpoints from every range in INVISIBLE_RANGES.
        for &(start, end) in INVISIBLE_RANGES {
            for cp in [start, end] {
                let ch = char::from_u32(cp).expect("valid scalar");
                assert!(is_invisible(ch), "expected invisible for U+{cp:04X}");
            }
        }
        assert_eq!(
            strip_invisible("he\u{200B}ll\u{202E}o\u{FEFF}\t\nworld\u{E0001}\u{FFF9}\u{180F}\u{E0080}\u{13430}\u{070F}"),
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
