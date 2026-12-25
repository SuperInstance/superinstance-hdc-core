//! # Hyperdimensional Computing Module
//!
//! Provides 1024-bit hypervector operations for representing concepts as
//! high-dimensional "concept masks."
//!
//! Key operations:
//! - **XOR Binding**: Associates two vectors (A XOR B)
//! - **Permutation**: Shifts bits to encode sequence (rotate for ordering)
//! - **Bundling**: Combines multiple vectors into one (majority rule)
//! - **Hamming Distance**: Measures similarity via POPCNT
//!
//! ## Theory
//!
//! In HDC, concepts are represented as high-dimensional vectors (>1000 bits).
//! The high dimensionality allows:
//! - Near-orthogonality of random vectors (pairs have ~50% hamming distance)
//! - Robustness to noise (small bit flips don't change semantic meaning)
//! - Composability via XOR (binding) and permutation (sequencing)

use crate::fingerprint::{fingerprint, multi_fingerprint};

/// Number of 64-bit words in a hypervector (1024 bits / 64 = 16)
pub const HYPERVECTOR_WORDS: usize = 16;
/// Number of atomic fingerprints to bundle into a hypervector
pub const BUNDLE_SIZE: usize = 16;
/// Seed of the fixed vector that decides ties when bundling an even number.
const TIE_SEED: u64 = 0x7E1B_4EA4_0C3D_9A51;

/// A 1024-bit hypervector for representing concepts.
///
/// Hypervectors are the fundamental unit of representation in HDC.
/// They can be bound (XOR), permuted (rotated), and bundled (majority rule).
///
/// # Representation
///
/// Internally, a hypervector is stored as an array of 16 u64 words,
/// providing 1024 bits of storage. This aligns with modern CPU cache lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperVector(pub [u64; HYPERVECTOR_WORDS]);

impl Default for HyperVector {
    fn default() -> Self {
        Self([0u64; HYPERVECTOR_WORDS])
    }
}

impl HyperVector {
    /// Create a hypervector from a single 64-bit fingerprint (broadcasts to all words).
    ///
    /// When we have a single fingerprint that we want to expand into a full
    /// hypervector, we broadcast it across all words. This is useful for
    /// creating atomic hypervectors from fingerprints.
    pub fn from_fingerprint(fp: u64) -> Self {
        Self([fp; HYPERVECTOR_WORDS])
    }

    /// Create a hypervector from a 128-bit seed (combines two fingerprints).
    ///
    /// This creates more entropy by XORing the seed with itself shifted,
    /// producing a pseudo-random but deterministic pattern.
    pub fn from_seed(seed: u64) -> Self {
        let mut words = [0u64; HYPERVECTOR_WORDS];
        for (i, word) in words.iter_mut().enumerate() {
            // Mix seed with position for varied pattern
            *word = seed
                .wrapping_mul(0x9E3779B97F4A7C15_u64)
                .wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15_u64));
            *word = word.rotate_right(i as u32 * 3);
        }
        Self(words)
    }

    /// Create a hypervector from text using bundling of atomic fingerprints.
    ///
    /// This is the primary way to create semantic hypervectors.
    /// The text is split into atomic fingerprints and bundled together.
    pub fn from_text(text: &str, seed: u64) -> Self {
        let fingerprints = multi_fingerprint(text, seed, BUNDLE_SIZE);
        let atoms: Vec<_> = fingerprints
            .into_iter()
            .map(HyperVector::from_fingerprint)
            .collect();

        atoms[0].bundle(&atoms[1..])
    }

    /// Create a hypervector from raw 1024-bit content.
    pub fn from_raw(bytes: &[u8; 128]) -> Self {
        let mut words = [0u64; HYPERVECTOR_WORDS];
        for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*chunk);
        }
        Self(words)
    }

    /// Get raw 128-byte representation.
    pub fn to_raw(&self) -> [u8; 128] {
        let mut bytes = [0u8; 128];
        for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(&self.0) {
            *chunk = word.to_le_bytes();
        }
        bytes
    }

    /// XOR this hypervector with another (binding operation).
    ///
    /// XOR binding is the primary operation for associating concepts.
    /// Given A and B, A XOR B represents "A bound to B".
    ///
    /// Properties:
    /// - Self-inverse: (A XOR B) XOR B = A
    /// - Commutative: A XOR B = B XOR A
    pub fn xor(&self, other: &HyperVector) -> Self {
        let mut result = HyperVector::default();
        for i in 0..HYPERVECTOR_WORDS {
            result.0[i] = self.0[i] ^ other.0[i];
        }
        result
    }

    /// XOR binding with a single fingerprint (faster).
    #[inline]
    pub fn xor_fp(&self, fp: u64) -> Self {
        let mut result = HyperVector::default();
        for i in 0..HYPERVECTOR_WORDS {
            result.0[i] = self.0[i] ^ fp;
        }
        result
    }

    /// Rotate the hypervector by a given number of 64-bit words (permutation).
    ///
    /// Permutation is used to encode sequence and order.
    /// "A then B" is encoded differently than "B then A" by permuting between bindings.
    ///
    /// # Arguments
    ///
    /// * `shift` - Number of 64-bit word positions to shift (0-15)
    #[inline]
    pub fn rotate(&self, shift: usize) -> Self {
        let shift = shift % HYPERVECTOR_WORDS;
        if shift == 0 {
            return *self;
        }

        let mut result = [0u64; HYPERVECTOR_WORDS];
        for (i, out) in result.iter_mut().enumerate() {
            *out = self.0[(i + HYPERVECTOR_WORDS - shift) % HYPERVECTOR_WORDS];
        }
        Self(result)
    }

    /// Bitwise rotation of a hypervector (shifts bits within each word).
    ///
    /// This is different from word rotation - here we rotate within each 64-bit word.
    #[inline]
    pub fn bit_rotate(&self, bits: usize) -> Self {
        let mut result = [0u64; HYPERVECTOR_WORDS];
        for (out, word) in result.iter_mut().zip(&self.0) {
            *out = word.rotate_right((bits % 64) as u32);
        }
        Self(result)
    }

    /// Bundle this hypervector with another (majority rule).
    ///
    /// Bundling combines multiple hypervectors into one via majority rule.
    /// For each bit position, the output is 1 if more than half of the
    /// inputs have a 1 in that position. On an exact tie (even number of
    /// inputs) the bit comes from a fixed pseudo-random vector, so the result
    /// does not depend on the order of the inputs.
    ///
    /// This is the operation for "collecting" concepts into a single representation.
    pub fn bundle(&self, others: &[HyperVector]) -> Self {
        let inputs = others.len() + 1;
        let tie = HyperVector::from_seed(TIE_SEED);
        let mut result = HyperVector::default();
        for (i, out) in result.0.iter_mut().enumerate() {
            for bit in 0..64 {
                let ones = std::iter::once(self)
                    .chain(others)
                    .filter(|v| v.0[i] >> bit & 1 == 1)
                    .count();
                let set = ones * 2 > inputs || (ones * 2 == inputs && tie.0[i] >> bit & 1 == 1);
                *out |= u64::from(set) << bit;
            }
        }
        result
    }

    /// Compute Hamming distance to another hypervector.
    ///
    /// Returns the number of bits that differ between the two vectors.
    /// On modern CPUs with POPCNT, this is a single instruction per word.
    #[inline]
    pub fn hamming_distance(&self, other: &HyperVector) -> u32 {
        let mut distance = 0u32;
        for i in 0..HYPERVECTOR_WORDS {
            distance += (self.0[i] ^ other.0[i]).count_ones();
        }
        distance
    }

    /// Compute normalized similarity (1 - hamming_distance / 1024).
    ///
    /// Returns a value between 0.0 (opposite) and 1.0 (identical).
    #[inline]
    pub fn similarity(&self, other: &HyperVector) -> f64 {
        let dist = self.hamming_distance(other);
        1.0 - (dist as f64 / 1024.0)
    }

    /// Get the bit density (ratio of 1-bits to total bits).
    ///
    /// Random hypervectors have ~50% density. Departures from 50% indicate
    /// structure or bias in the encoding.
    pub fn bit_density(&self) -> f64 {
        let ones = self.0.iter().map(|w| w.count_ones()).sum::<u32>();
        ones as f64 / 1024.0
    }

    /// Get the total number of 1 bits.
    pub fn popcount(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    /// Check if this is a zero vector.
    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|w| *w == 0)
    }

    /// Create a zero vector.
    pub fn zero() -> Self {
        Self::default()
    }

    /// Create a uniform vector (all 1s).
    pub fn all_ones() -> Self {
        Self([u64::MAX; HYPERVECTOR_WORDS])
    }
}

/// Encode a sequence of words into a hypervector.
///
/// Each word's vector is bit-rotated by `7 * position` (mod 64), then all are
/// XORed together.
///
/// This encoding ensures that:
/// - "A then B" produces a different vector than "B then A"
/// - The sequence is order-sensitive
///
/// Rotations repeat every 64 positions.
///
/// # Arguments
///
/// * `words` - The words in the sequence
/// * `seed` - Seed for fingerprint generation
pub fn permute_sequence(words: &[&str], seed: u64) -> HyperVector {
    let mut result = HyperVector::default();

    for (i, word) in words.iter().enumerate() {
        let hv = HyperVector::from_fingerprint(fingerprint(word, seed));
        result = result.xor(&hv.bit_rotate((i % 64) * 7 % 64));
    }

    result
}

/// Encode a bag of words (order-independent) into a hypervector.
///
/// Uses simple bundling, so "hello world" and "world hello" produce the same vector.
///
/// # Arguments
///
/// * `words` - The words in the bag
/// * `seed` - Seed for fingerprint generation
pub fn bundle_words(words: &[&str], seed: u64) -> HyperVector {
    let hypervectors: Vec<_> = words
        .iter()
        .map(|w| HyperVector::from_fingerprint(fingerprint(w, seed)))
        .collect();

    if hypervectors.is_empty() {
        return HyperVector::zero();
    }

    hypervectors[0].bundle(&hypervectors[1..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hypervector_from_fingerprint() {
        let hv = HyperVector::from_fingerprint(0xDEADBEEF);
        for word in &hv.0 {
            assert_eq!(*word, 0xDEADBEEF);
        }
    }

    #[test]
    fn test_hypervector_xor_self_inverse() {
        let a = HyperVector::from_seed(0xDEAD);
        let b = HyperVector::from_seed(0xBEEF);
        let c = a.xor(&b);
        let d = c.xor(&b);
        assert_eq!(a, d, "XOR should be self-inverse");
    }

    #[test]
    fn test_hypervector_xor_commutative() {
        let a = HyperVector::from_seed(0xDEAD);
        let b = HyperVector::from_seed(0xBEEF);
        let ab = a.xor(&b);
        let ba = b.xor(&a);
        assert_eq!(ab, ba, "XOR should be commutative");
    }

    #[test]
    fn test_hypervector_rotate() {
        let hv = HyperVector::from_fingerprint(0x123456789ABCDEF0);
        let rotated = hv.rotate(1);

        // After rotating by 1 word, the first word should have the old last word's value
        assert_eq!(rotated.0[0], hv.0[15]);
        assert_eq!(rotated.0[1], hv.0[0]);
    }

    #[test]
    fn test_hypervector_hamming_distance() {
        let a = HyperVector::from_fingerprint(0xFFFFFFFFFFFFFFFF);
        let b = HyperVector::from_fingerprint(0x0000000000000000);
        let dist = a.hamming_distance(&b);
        assert_eq!(dist, 1024, "Max distance should be 1024 bits");
    }

    #[test]
    fn test_hypervector_hamming_self() {
        let a = HyperVector::from_seed(0x12345);
        let dist = a.hamming_distance(&a);
        assert_eq!(dist, 0, "Self distance should be 0");
    }

    #[test]
    fn test_hypervector_bit_density() {
        let hv = HyperVector::from_seed(0xDEAD);
        let density = hv.bit_density();
        assert!(
            density > 0.3 && density < 0.7,
            "Random-ish vector should be ~50% dense"
        );
    }

    #[test]
    fn test_hypervector_bundle() {
        let a = HyperVector::from_fingerprint(0xFFFFFFFFFFFFFFFF);
        let b = HyperVector::from_fingerprint(0x0000000000000000);
        let c = HyperVector::from_fingerprint(0xFFFFFFFFFFFFFFFF);
        let bundled = a.bundle(&[b, c]);

        // All bits should be 1 since 2 out of 3 have 1
        assert_eq!(bundled.0, [u64::MAX; HYPERVECTOR_WORDS]);
    }

    #[test]
    fn test_permute_sequence_different_order() {
        let seed = 0xDEAD;
        let ab = permute_sequence(&["A", "B"], seed);
        let ba = permute_sequence(&["B", "A"], seed);
        assert_ne!(ab, ba, "Different orders should produce different vectors");
    }

    #[test]
    fn test_permute_sequence_same_order() {
        let seed = 0xDEAD;
        let a = permute_sequence(&["hello", "world"], seed);
        let b = permute_sequence(&["hello", "world"], seed);
        assert_eq!(a, b, "Same order should produce same vector");
    }

    #[test]
    fn test_bundle_words_order_independent() {
        let seed = 0xDEAD;
        let ab = bundle_words(&["A", "B"], seed);
        let ba = bundle_words(&["B", "A"], seed);
        assert_eq!(ab, ba, "Bundle should be order-independent");
    }

    #[test]
    fn test_hypervector_from_text() {
        // The atoms are different broadcast fingerprints; their majority is
        // neither all zeros nor all ones.
        let hv = HyperVector::from_text("test", 0xDEAD);
        assert!((0.2..0.8).contains(&hv.bit_density()));
    }

    #[test]
    fn test_hypervector_popcount() {
        let hv = HyperVector::from_fingerprint(0xAAAAAAAAAAAAAAAA);
        let ones = hv.0[0].count_ones();
        assert_eq!(hv.popcount(), ones * HYPERVECTOR_WORDS as u32);
    }

    #[test]
    fn test_hypervector_raw_conversion() {
        let hv = HyperVector::from_seed(0x12345678);
        let bytes = hv.to_raw();
        let restored = HyperVector::from_raw(&bytes);
        assert_eq!(
            hv, restored,
            "Round-trip via raw bytes should preserve vector"
        );
    }

    #[test]
    fn test_similarity_range() {
        let a = HyperVector::from_seed(0xDEAD);
        let b = HyperVector::from_seed(0xBEEF);
        let sim = a.similarity(&b);
        assert!((0.0..=1.0).contains(&sim), "Similarity should be in [0, 1]");
    }
}
