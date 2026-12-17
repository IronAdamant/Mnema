//! Pure-`std` Unicode NFKC subset normalizer (compatibility decomposition,
//! linear-time canonical ordering, and canonical composition).
//!
//! Zero external crates, zero `unsafe` code. Imports only `std` and
//! `super::unicode_tables`.
//!
//! # Scope (NFKC Subset)
//!
//! **Folded:**
//! - Hangul syllables (`U+AC00..=U+D7A3`, algorithmic decomposition and composition)
//! - Fullwidth ASCII (`U+FF01..=U+FF5E`) and fullwidth currency/punctuation (`U+FFE0..=U+FFE6`)
//! - Compatibility and ideographic spaces (`U+00A0`, `U+2000..=U+200A`, `U+202F`, `U+205F`, `U+3000`)
//! - Circled ASCII letters/digits and parenthesised lowercase Latin (`U+2460..=U+24EA`)
//! - Mathematical Alphanumeric Latin letters (`U+1D400..=U+1D6A3`) and digits (`U+1D7CE..=U+1D7FF`)
//! - Latin ligatures and compatibility letters (`IJ`, `ij`, long s, `DZ`/`LJ`/`NJ`, `ff`..`st`)
//! - Superscripts, ordinals, subscripts, Roman numerals, vulgar fractions, and selected letterlike symbols
//! - Precomposed Latin, Greek tonos, and Cyrillic `Ё`/`ё`/`Й`/`й` pairs with canonical ordering
//!   for common combining marks in `U+0300..=U+034C`
//!
//! **Not folded (left unchanged):**
//! - Halfwidth katakana (`U+FF65..=U+FF9F`) and halfwidth Hangul jamo
//! - Squared CJK/Latin units and enclosed CJK symbols (such as `㎏`, `U+3200..=U+33FF`)
//! - CJK Compatibility Ideographs (`U+F900..=U+FAFF`, `U+2F800..=U+2FA1F`)
//! - Arabic Presentation Forms and Arabic ligatures (`U+FB50..=U+FDFF`, `U+FE70..=U+FEFC`)
//! - Mathematical Greek letters (`U+1D6A8..=U+1D7CB`) and scripts outside Latin, Greek, Cyrillic, and Hangul

use super::unicode_tables::{compat_decomposition, CANONICAL_PAIRS};

const HANGUL_S_BASE: u32 = 0xAC00;
const HANGUL_L_BASE: u32 = 0x1100;
const HANGUL_V_BASE: u32 = 0x1161;
const HANGUL_T_BASE: u32 = 0x11A7;
const HANGUL_L_COUNT: u32 = 19;
const HANGUL_V_COUNT: u32 = 21;
const HANGUL_T_COUNT: u32 = 28;
const HANGUL_N_COUNT: u32 = HANGUL_V_COUNT * HANGUL_T_COUNT; // 588
const HANGUL_S_COUNT: u32 = HANGUL_L_COUNT * HANGUL_N_COUNT; // 11172

#[cfg(test)]
static CANONICAL_ORDER_STEPS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn bump_order_steps(n: usize) {
    CANONICAL_ORDER_STEPS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(not(test))]
#[inline]
fn bump_order_steps(_n: usize) {}

/// Pure-`std` Unicode NFKC subset normalization (compatibility decomposition,
/// linear-time canonical ordering, and canonical composition).
///
/// Folds Hangul syllables, fullwidth ASCII and punctuation, compatibility spaces,
/// circled/parenthesised ASCII, mathematical alphanumeric Latin letters and digits,
/// Latin ligatures, superscripts/subscripts, Roman numerals, vulgar fractions,
/// selected letterlike symbols, and common precomposed Latin/Greek/Cyrillic pairs
/// (including Turkish `İ` = `I` + `U+0307`).
///
/// Does not fold halfwidth katakana, squared CJK units (such as `㎏`), CJK
/// compatibility ideographs, Arabic ligatures, mathematical Greek, or scripts
/// outside Latin, Greek, Cyrillic, and Hangul.
pub fn nfkc_normalize(input: &str) -> String {
    let mut chars: Vec<char> = Vec::with_capacity(input.len());
    for ch in input.chars() {
        decompose_nfkd(ch, &mut chars);
    }
    canonical_order(&mut chars);
    canonical_compose(&mut chars);
    chars.into_iter().collect()
}

fn decompose_nfkd(ch: char, out: &mut Vec<char>) {
    let cp = ch as u32;

    if cp < 0x80 {
        out.push(ch);
        return;
    }

    // Hangul syllable algorithmic decomposition.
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

    // Fullwidth ASCII U+FF01..=U+FF5E -> U+0021..=U+007E.
    if (0xFF01..=0xFF5E).contains(&cp) {
        if let Some(ascii) = char::from_u32(cp - 0xFEE0) {
            out.push(ascii);
            return;
        }
    }

    // Circled ASCII letters, circled digits, and parenthesised lowercase letters.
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

    // Mathematical Alphanumeric Symbols (Latin styles and digits).
    if let Some(mapped) = map_math_alphanumeric(cp) {
        out.push(mapped);
        return;
    }

    // Compatibility string decompositions.
    if let Some(compat) = compat_decomposition(ch) {
        for sub in compat.chars() {
            decompose_nfkd(sub, out);
        }
        return;
    }

    // Canonical single-step decomposition.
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
    // Reserved unassigned slots in Mathematical Alphanumeric Symbols.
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
    // 13 Latin alphabet styles: 52 slots each (26 uppercase + 26 lowercase) in 0x1D400..=0x1D6A3.
    if (0x1D400..=0x1D6A3).contains(&cp) {
        let offset = (cp - 0x1D400) % 52;
        return if offset < 26 {
            char::from_u32(b'A' as u32 + offset)
        } else {
            char::from_u32(b'a' as u32 + (offset - 26))
        };
    }
    // 5 Mathematical digit styles: 10 digits each in 0x1D7CE..=0x1D7FF.
    if (0x1D7CE..=0x1D7FF).contains(&cp) {
        let offset = (cp - 0x1D7CE) % 10;
        return char::from_u32(b'0' as u32 + offset);
    }
    None
}

fn canonical_decompose_pair(ch: char) -> Option<(char, char)> {
    for &(pre, base, comb) in CANONICAL_PAIRS {
        if pre == ch {
            return Some((base, comb));
        }
    }
    None
}

fn canonical_compose_pair(base: char, comb: char) -> Option<char> {
    let b = base as u32;
    let c = comb as u32;
    // Hangul L + V -> LV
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

/// Stable O(N) canonical reordering of combining-mark runs by combining class.
///
/// Short runs (`<= 16`) use in-place insertion sort with zero allocation.
/// Longer unsorted runs use a stable 256-bucket counting sort keyed on the
/// `u8` combining class so pathological inputs (such as 512 KiB of combining
/// marks) stay strictly linear instead of quadratic.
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
        let run = &mut chars[start..i];
        let track = run.len() >= 10;
        if track {
            bump_order_steps(run.len());
        }
        if run.len() <= 1 {
            continue;
        }
        if run.len() <= 16 {
            for j in 1..run.len() {
                let mut k = j;
                while k > 0 && combining_class(run[k - 1]) > combining_class(run[k]) {
                    run.swap(k - 1, k);
                    k -= 1;
                    if track {
                        bump_order_steps(1);
                    }
                }
            }
            continue;
        }
        let mut already_sorted = true;
        let mut prev_ccc = combining_class(run[0]);
        for &ch in &run[1..] {
            let ccc = combining_class(ch);
            if prev_ccc > ccc {
                already_sorted = false;
                break;
            }
            prev_ccc = ccc;
        }
        if track {
            bump_order_steps(run.len());
        }
        if already_sorted {
            continue;
        }

        let mut counts = [0usize; 256];
        for &ch in run.iter() {
            counts[combining_class(ch) as usize] += 1;
        }
        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for (offset, &count) in offsets.iter_mut().zip(counts.iter()) {
            *offset = sum;
            sum += count;
        }
        let mut scratch = vec!['\0'; run.len()];
        for &ch in run.iter() {
            let b = combining_class(ch) as usize;
            scratch[offsets[b]] = ch;
            offsets[b] += 1;
        }
        run.copy_from_slice(&scratch);
        if track {
            bump_order_steps(run.len() * 2);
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
    use super::super::unicode::tombstone_hash;
    use super::*;

    static STEP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn measure_steps(f: impl FnOnce()) -> usize {
        let _guard = STEP_TEST_LOCK.lock().expect("lock step counter");
        CANONICAL_ORDER_STEPS.store(0, std::sync::atomic::Ordering::Relaxed);
        f();
        CANONICAL_ORDER_STEPS.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn canonical_order_preserves_stability_on_long_combining_runs() {
        let _guard = STEP_TEST_LOCK.lock().expect("lock step counter");
        // 30 combining marks mixing CCC 230 (\u{0301}, \u{0300}), 220 (\u{0323}),
        // 202 (\u{0327}), and 1 (\u{0334}), forcing the counting-sort path (> 16).
        let pattern = "\u{0301}\u{0323}\u{0300}\u{0327}\u{0334}";
        let input = format!("a{}", pattern.repeat(6));
        let mut chars: Vec<char> = input.chars().collect();
        canonical_order(&mut chars);

        let expected = format!(
            "a{}{}{}{}",
            "\u{0334}".repeat(6),
            "\u{0327}".repeat(6),
            "\u{0323}".repeat(6),
            "\u{0301}\u{0300}".repeat(6),
        );
        let actual: String = chars.into_iter().collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn tombstone_hash_on_combining_marks_scales_linearly() {
        // Alternating CCC 230 and CCC 202 is worst-case for insertion sort (~16x at 4n).
        let small = "\u{0301}\u{0327}".repeat(500); // 1,000 combining marks
        let large = "\u{0301}\u{0327}".repeat(2_000); // 4,000 combining marks (4x)

        let steps_n = measure_steps(|| {
            let h = tombstone_hash(&small);
            assert_eq!(h.len(), 64);
        });
        let steps_4n = measure_steps(|| {
            let h = tombstone_hash(&large);
            assert_eq!(h.len(), 64);
        });
        assert!(steps_n > 0);
        // Linear scaling gives ~4x; quadratic insertion sort gives ~16x.
        assert!(
            steps_4n <= steps_n * 6,
            "expected linear work scaling at 4n (<= 6x): steps_n={steps_n}, steps_4n={steps_4n}"
        );

        // Full 512 KiB adversarial payload of alternating combining marks (262,144 chars).
        let payload_512k = "\u{0301}\u{0327}".repeat(131_072);
        assert_eq!(payload_512k.len(), 524_288);
        let char_count = payload_512k.chars().count();
        let steps_512k = measure_steps(|| {
            let h = tombstone_hash(&payload_512k);
            assert_eq!(h.len(), 64);
        });
        assert!(
            steps_512k <= char_count * 6,
            "expected linear work bound on 512 KiB combining marks: steps={steps_512k}, chars={char_count}"
        );
    }

    #[test]
    fn nfkc_subset_leaves_out_of_scope_scripts_unchanged() {
        // Documented exclusions from the pure-std NFKC subset:
        // halfwidth katakana, squared CJK unit, CJK compatibility ideograph, Arabic presentation form.
        for unchanged in ["\u{FF71}", "\u{338F}", "\u{F900}", "\u{FB50}"] {
            assert_eq!(nfkc_normalize(unchanged), unchanged);
        }
    }
}
