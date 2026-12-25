//! # SIMD Batch Comparison Module
//!
//! Batch comparison for HDC fingerprints.
//!
//! FM's CPU breakthrough finding showed AVX-512 is 5.5x faster than GPU
//! for constraint checking. This module brings that same advantage to
//! HDC fingerprint comparison.
//!
//! ## Modes
//!
//! `SimdMode::Scalar` is the default. `SimdMode::Avx512` uses the kernel in
//! [`crate::simd_avx512`]. [`crate::AutoBatch`] picks for you.
//!
//! ## Usage
//!
//! ```rust
//! use superinstance_hdc_core::simd::{SimdBatch, SimdMode};
//!
//! let batch = SimdBatch::new(vec![0x1111, 0x2222, 0x3333]);
//! let results = batch.compare_against(0xDEADBEEF, 10);
//! ```

use crate::fingerprint::fingerprint;
#[cfg(target_arch = "x86_64")]
use crate::simd_avx512::batch_compare_avx512;

/// SIMD operation mode
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimdMode {
    /// Portable scalar fallback (works everywhere)
    #[default]
    Scalar,
    /// AVX-512 512-bit operations (x86_64 only, checked at runtime)
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// AVX2 256-bit operations (x86_64)
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

/// A batch of fingerprints ready for SIMD comparison.
///
/// This struct holds a vector of 64-bit fingerprints and provides
/// batched comparison operations against a query fingerprint.
#[derive(Debug, Clone)]
pub struct SimdBatch {
    /// The fingerprints in this batch
    pub fingerprints: Vec<u64>,
    /// The SIMD mode to use for operations
    pub mode: SimdMode,
}

/// Result of a batch comparison
#[derive(Debug, Clone)]
pub struct BatchResult {
    /// Index in the batch of the match
    pub index: usize,
    /// The Hamming distance
    pub distance: u32,
    /// Whether this is within threshold
    pub is_match: bool,
}

impl SimdBatch {
    /// Create a new batch from a vector of fingerprints
    pub fn new(fingerprints: Vec<u64>) -> Self {
        Self {
            fingerprints,
            mode: SimdMode::default(),
        }
    }

    /// Create a batch from text inputs
    pub fn from_texts(texts: &[&str], seed: u64) -> Self {
        let fingerprints: Vec<u64> = texts.iter().map(|text| fingerprint(text, seed)).collect();
        Self::new(fingerprints)
    }

    /// Compare all fingerprints in the batch against a query
    ///
    /// Returns all results where distance <= threshold
    pub fn compare_against(&self, query: u64, threshold: u32) -> Vec<BatchResult> {
        match self.mode {
            SimdMode::Scalar => compare_scalar(&self.fingerprints, query, threshold),
            // Falls back to scalar by itself if the CPU lacks the features.
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx512 => batch_compare_avx512(&self.fingerprints, query, threshold),
            // There is no AVX2 kernel yet.
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2 => compare_scalar(&self.fingerprints, query, threshold),
        }
    }

    /// Get the number of fingerprints in the batch
    pub fn len(&self) -> usize {
        self.fingerprints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fingerprints.is_empty()
    }
}

/// Compare a query against multiple SRAM records in batch
///
/// This is the high-level API for batch judgment. It takes:
/// - A query fingerprint
/// - A slice of record fingerprints
/// - A threshold
///
/// And returns all matches within the threshold.
pub fn batch_judge(query: u64, records: &[u64], threshold: u32) -> Vec<BatchResult> {
    compare_scalar(records, query, threshold)
}

/// Batch judge multiple queries against multiple records
///
/// Returns a matrix: `Vec<Vec<BatchResult>>` where outer index = query,
/// inner Vec = matches for that query.
pub fn batch_judge_multi(
    queries: &[u64],
    records: &[u64],
    threshold: u32,
) -> Vec<Vec<BatchResult>> {
    queries
        .iter()
        .map(|&query| compare_scalar(records, query, threshold))
        .collect()
}

/// The portable loop. Every other path must return exactly this.
pub(crate) fn compare_scalar(records: &[u64], query: u64, threshold: u32) -> Vec<BatchResult> {
    records
        .iter()
        .enumerate()
        .filter_map(|(index, &fp)| {
            let distance = (query ^ fp).count_ones();
            (distance <= threshold).then_some(BatchResult {
                index,
                distance,
                is_match: true,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_compare_basic() {
        let batch = SimdBatch::new(vec![0x1111, 0x2222, 0x3333]);
        let results = batch.compare_against(0x1111, 0);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].index, 0);
        assert_eq!(results[0].distance, 0);
    }

    #[test]
    fn test_batch_compare_threshold() {
        // Create batch with similar and dissimilar values
        let batch = SimdBatch::new(vec![
            0xFFFFFFFFFFFFFFFF,
            0x0000000000000000,
            0xFFFFFFFFFFFFFFFE, // 1 bit different from first
        ]);

        let results = batch.compare_against(0xFFFFFFFFFFFFFFFF, 1);
        assert_eq!(results.len(), 2); // First and third (1 bit off)
    }

    #[test]
    fn test_batch_from_texts() {
        let batch = SimdBatch::from_texts(&["hello", "world", "hello"], 0xDEAD);
        assert_eq!(batch.len(), 3);

        // "hello" should match itself
        let query = fingerprint("hello", 0xDEAD);
        let results = batch.compare_against(query, 0);
        assert_eq!(results.len(), 2); // Two "hello" entries
    }

    #[test]
    fn test_batch_judge_function() {
        let records = vec![0x1111, 0x2222, 0x3333];
        let results = batch_judge(0x1111, &records, 0);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].index, 0);
    }

    #[test]
    fn test_batch_judge_multi() {
        let records = vec![0x1111, 0x2222, 0x3333];
        let queries = vec![0x1111, 0x9999]; // First matches, second doesn't
        let results = batch_judge_multi(&queries, &records, 0);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].len(), 1); // First query matches 0x1111
        assert_eq!(results[1].len(), 0); // Second query matches nothing
    }

    #[test]
    fn test_empty_batch() {
        let batch = SimdBatch::new(vec![]);
        assert!(batch.is_empty());
        let results = batch.compare_against(0xDEAD, 64);
        assert!(results.is_empty());
    }
}
