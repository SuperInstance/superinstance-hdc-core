//! # SuperInstance HDC Core
//!
//! Hyperdimensional Computing Core for bit-level agent cognition.
//!
//! ## Overview
//!
//! This crate provides tools for building memory-mapped SRAM images of repository
//! "lessons" - encoded as 64-bit fingerprints that can be matched against student
//! inputs using hardware-level XOR + POPCNT operations.
//!
//! ## Key Concepts
//!
//! - **Bit-Fingerprinting**: MurmurHash3 → 64-bit fingerprints for concept lookup
//! - **Bloom Filters**: First-pass fuzzy matching before expensive operations
//! - **XOR + POPCNT**: Hardware-level Hamming distance judgment
//! - **Hyperdimensional Vectors**: 1024-bit concept masks built from bundled atomic fingerprints
//! - **Cache-Line Alignment**: 64-byte aligned SRAM records, one per cache line
//!
//! ## Modules
//!
//! - [`mod@fingerprint`]: MurmurHash3 → 64-bit fingerprints
//! - [`bloom`]: Bloom filter for fast fuzzy matching
//! - [`sram`]: 64-byte aligned SRAM record + file loader
//! - [`hdc`]: 1024-bit hypervector operations
//! - [`mod@judge`]: XOR-POPCNT hardware-level judgment
//!
//! ## Usage
//!
//! ```rust,no_run
//! use superinstance_hdc_core::{judge, SramImage};
//!
//! // Judge an input against an SRAM image
//! let sram = SramImage::load_from_file("logic.sram").unwrap();
//! let result = judge(&sram, "your input here", 0xDEADBEEF, 10);
//! ```

pub mod auto;
pub mod bloom;
pub mod fingerprint;
pub mod hdc;
pub mod judge;
pub mod simd;
pub mod simd_avx512;
pub mod sram;

pub use auto::AutoBatch;
pub use bloom::BloomFilter;
pub use fingerprint::fingerprint;
pub use hdc::{bundle_words, permute_sequence, HyperVector};
pub use judge::{judge, judge_batch, judge_detailed, Judgment, DEFAULT_THRESHOLD, MAX_THRESHOLD};
pub use simd::{batch_judge, batch_judge_multi, BatchResult, SimdBatch, SimdMode};
pub use simd_avx512::{batch_compare_avx512, has_avx512_bitalg, has_avx512_vpopcntdq};
pub use sram::{SramImage, SramImageBuilder, SramRecord};

/// Lesson ID type alias for clarity
pub type LessonId = u32;

/// Result type for crate operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for HDC operations
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    InvalidImage(String),
    Bloom(String),
    InvalidParam(String),
}

// Written by hand so that `--no-default-features` (WASM) builds.
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "IO error: {e}"),
            Error::InvalidImage(m) => write!(f, "Invalid SRAM image: {m}"),
            Error::Bloom(m) => write!(f, "Bloom filter error: {m}"),
            Error::InvalidParam(m) => write!(f, "Invalid parameter: {m}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fingerprint_deterministic() {
        let text = "hello world";
        let seed = 0xDEADBEEF;
        let a = fingerprint(text, seed);
        let b = fingerprint(text, seed);
        assert_eq!(a, b, "Same text+seed must produce same fingerprint");
    }

    #[test]
    fn test_fingerprint_different_seeds() {
        let text = "hello world";
        let a = fingerprint(text, 0xAAAA);
        let b = fingerprint(text, 0xBBBB);
        assert_ne!(a, b, "Different seeds must produce different fingerprints");
    }

    #[test]
    fn test_fingerprint_different_texts() {
        let seed = 0xDEADBEEF;
        let a = fingerprint("hello", seed);
        let b = fingerprint("world", seed);
        assert_ne!(a, b, "Different texts must produce different fingerprints");
    }

    #[test]
    fn test_hypervector_creation() {
        // Use from_seed for random vectors.
        let hv = HyperVector::from_seed(0xDEADBEEF);
        let density = hv.bit_density();
        assert!(
            density > 0.3 && density < 0.7,
            "from_seed should produce ~50% dense vector"
        );
    }

    #[test]
    fn test_hypervector_xor() {
        let a = HyperVector::from_text("hello", 0xDEAD);
        let b = HyperVector::from_text("world", 0xBEEF);
        let c = a.xor(&b);
        let d = c.xor(&a); // should get back to b-ish
        let dist = d.hamming_distance(&b);
        assert_eq!(dist, 0, "XOR is self-inverse");
    }

    #[test]
    fn test_hypervector_hamming() {
        let a = HyperVector::from_text("test", 0x1234);
        let dist = a.hamming_distance(&a);
        assert_eq!(dist, 0, "Hamming distance to self is 0");
    }

    #[test]
    fn test_bloom_insert_and_check() {
        let mut bloom = BloomFilter::with_capacity(100, 0.01);
        let fp = fingerprint("test", 0xDEAD);
        bloom.insert(fp);
        assert!(bloom.contains(fp), "Inserted fingerprint should be found");
        assert!(
            !bloom.contains(fp + 1),
            "Non-inserted fingerprint should not be found (with low FPR)"
        );
    }
}
