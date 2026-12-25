//! # Fingerprint Module
//!
//! Provides MurmurHash3-based 64-bit fingerprinting for text concepts.
//!
//! MurmurHash3 is a fast, non-crypto hash function ideal for generating
//! deterministic 64-bit fingerprints from arbitrary text.

/// Generate a 64-bit fingerprint for the given text using MurmurHash3.
///
/// This function uses MurmurHash3 64-bit variant to produce a fast,
/// deterministic hash suitable for Bloom filters and SRAM record matching.
///
/// # Arguments
///
/// * `text` - The input text to fingerprint
/// * `seed` - A seed value to differentiate fingerprints for the same text
///
/// # Returns
///
/// A 64-bit unsigned integer fingerprint: the first half of MurmurHash3 x64_128.
/// For seeds up to `u32::MAX` it equals the reference implementation.
///
/// # Example
///
/// ```
/// use superinstance_hdc_core::fingerprint;
///
/// let fp = fingerprint("hello world", 0xDEADBEEF);
/// assert_eq!(fp, fingerprint("hello world", 0xDEADBEEF));
/// ```
#[inline]
pub fn fingerprint(text: &str, seed: u64) -> u64 {
    murmur3_x64_128_low(text.as_bytes(), seed)
}

const C1: u64 = 0x87c3_7b91_1142_53d5;
const C2: u64 = 0x4cf5_ad43_2745_937f;

fn mix1(k: u64) -> u64 {
    k.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2)
}

fn mix2(k: u64) -> u64 {
    k.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1)
}

fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^ (k >> 33)
}

/// MurmurHash3 x64_128, first 64 bits. Reads bytes, so any alignment works.
fn murmur3_x64_128_low(data: &[u8], seed: u64) -> u64 {
    // Up to 8 bytes, little-endian, zero-padded.
    fn word(bytes: &[u8]) -> u64 {
        let mut w = [0u8; 8];
        w[..bytes.len()].copy_from_slice(bytes);
        u64::from_le_bytes(w)
    }

    let (mut h1, mut h2) = (seed, seed);
    let (blocks, tail) = data.as_chunks::<16>();
    for block in blocks {
        h1 ^= mix1(word(&block[..8]));
        h1 = h1.rotate_left(27).wrapping_add(h2);
        h1 = h1.wrapping_mul(5).wrapping_add(0x52dc_e729);
        h2 ^= mix2(word(&block[8..]));
        h2 = h2.rotate_left(31).wrapping_add(h1);
        h2 = h2.wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }

    let (low, high) = tail.split_at(tail.len().min(8));
    // An empty part is zero, and both mixes leave zero unchanged.
    h2 ^= mix2(word(high));
    h1 ^= mix1(word(low));

    h1 ^= data.len() as u64;
    h2 ^= data.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1.wrapping_add(h2)
}

/// Generate multiple fingerprints for the same text with different seeds.
/// Useful for generating atomic fingerprints that will be bundled into
/// a hypervector.
pub fn multi_fingerprint(text: &str, base_seed: u64, count: usize) -> Vec<u64> {
    (0..count)
        .map(|i| fingerprint(text, base_seed.wrapping_add(i as u64)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fingerprint_empty_string() {
        let fp = fingerprint("", 0xDEAD);
        assert_ne!(fp, 0, "Empty string should still produce a hash");
    }

    #[test]
    fn test_fingerprint_deterministic() {
        let text = "test input";
        let seed = 0x12345678;
        let fp1 = fingerprint(text, seed);
        let fp2 = fingerprint(text, seed);
        assert_eq!(fp1, fp2, "Must be deterministic");
    }

    #[test]
    fn test_fingerprint_seed_sensitivity() {
        let text = "same text";
        let fp1 = fingerprint(text, 0x1111);
        let fp2 = fingerprint(text, 0x2222);
        assert_ne!(
            fp1, fp2,
            "Different seeds must produce different fingerprints"
        );
    }

    #[test]
    fn test_fingerprint_unicode() {
        let fp1 = fingerprint("héllo", 0xDEAD);
        let fp2 = fingerprint("héllo", 0xDEAD);
        assert_eq!(fp1, fp2, "Unicode must be handled correctly");
    }

    #[test]
    fn test_fingerprint_long_text() {
        let text = "a".repeat(10000);
        let fp = fingerprint(&text, 0xDEAD);
        assert_ne!(fp, 0, "Long text must produce valid hash");
    }

    #[test]
    fn test_multi_fingerprint() {
        let fps = multi_fingerprint("test", 0x1000, 5);
        assert_eq!(fps.len(), 5);
        // Each should be different (with very high probability)
        for i in 0..fps.len() {
            for j in (i + 1)..fps.len() {
                assert_ne!(fps[i], fps[j]);
            }
        }
    }
}
