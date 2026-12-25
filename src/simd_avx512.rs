//! # AVX-512 Intrinsics Implementation
//!
//! Real AVX-512 code for HDC batch comparison.
//! Uses VPXORQ + VPOPCNTQ on x86_64.
//!
//! ## Target Features Required
//!
//! - `avx512f` — Foundation (512-bit operations)
//! - `avx512vpopcntdq` — VPOPCNTQ (population count on 64-bit lanes)
//!
//! The intrinsics need Rust 1.89 or newer (the crate's `rust-version`).
//!
//! ## Runtime Detection
//!
//! [`has_avx512_vpopcntdq`] enables the fast path. Other CPUs and other
//! architectures use the scalar loop. No build flags are needed.

use crate::simd::{compare_scalar, BatchResult};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Check at runtime for the two features this module uses.
#[inline]
pub fn has_avx512_vpopcntdq() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Old name of [`has_avx512_vpopcntdq`], kept for callers.
///
/// Despite the name, it does not test BITALG: nothing here uses BITALG.
#[inline]
pub fn has_avx512_bitalg() -> bool {
    has_avx512_vpopcntdq()
}

/// AVX-512 batch compare entry point.
///
/// Returns every record within `threshold` bits of `query`, in index order.
/// Uses AVX-512 if available, scalar fallback otherwise.
pub fn batch_compare_avx512(records: &[u64], query: u64, threshold: u32) -> Vec<BatchResult> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vpopcntdq() {
            // SAFETY: both target features were just detected.
            return unsafe { batch_compare_avx512_inner(records, query, threshold) };
        }
    }

    compare_scalar(records, query, threshold)
}

/// 8 records per iteration: load, XOR with the query, popcount, compare.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn batch_compare_avx512_inner(
    records: &[u64],
    query: u64,
    threshold: u32,
) -> Vec<BatchResult> {
    let mut results = Vec::new();
    let query_vec = _mm512_set1_epi64(query as i64);
    let thresh_vec = _mm512_set1_epi64(i64::from(threshold));

    let (chunks, tail) = records.as_chunks::<8>();
    let tail_start = records.len() - tail.len();

    for (i, chunk) in chunks.iter().enumerate() {
        // SAFETY: `chunk` holds exactly 8 u64, and the load may be unaligned.
        let lanes = _mm512_loadu_si512(chunk.as_ptr().cast());
        let counts = _mm512_popcnt_epi64(_mm512_xor_epi64(lanes, query_vec));
        let mut mask = _mm512_cmple_epu64_mask(counts, thresh_vec);
        if mask == 0 {
            continue;
        }
        let mut distances = [0u64; 8];
        _mm512_storeu_si512(distances.as_mut_ptr().cast(), counts);
        // Lowest set bit first keeps the results in index order.
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            results.push(BatchResult {
                index: i * 8 + lane,
                distance: distances[lane] as u32,
                is_match: true,
            });
            mask &= mask - 1;
        }
    }

    results.extend(
        compare_scalar(tail, query, threshold)
            .into_iter()
            .map(|r| BatchResult {
                index: tail_start + r.index,
                ..r
            }),
    );
    results
}

/// XOR of two 1024-bit hypervectors, in two ZMM operations.
///
/// # Safety
///
/// The CPU must support `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn hypervector_xor_avx512(a: &[u64; 16], b: &[u64; 16], out: &mut [u64; 16]) {
    // Two ZMM loads cover all 16 words
    let a0 = _mm512_loadu_si512(a.as_ptr().cast());
    let a1 = _mm512_loadu_si512(a.as_ptr().add(8).cast());
    let b0 = _mm512_loadu_si512(b.as_ptr().cast());
    let b1 = _mm512_loadu_si512(b.as_ptr().add(8).cast());

    _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_xor_epi64(a0, b0));
    _mm512_storeu_si512(out.as_mut_ptr().add(8).cast(), _mm512_xor_epi64(a1, b1));
}

/// Hamming distance of two 1024-bit hypervectors.
///
/// # Safety
///
/// The CPU must support `avx512f` and `avx512vpopcntdq`
/// (see [`has_avx512_vpopcntdq`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
pub unsafe fn hypervector_hamming_avx512(a: &[u64; 16], b: &[u64; 16]) -> u32 {
    let a0 = _mm512_loadu_si512(a.as_ptr().cast());
    let a1 = _mm512_loadu_si512(a.as_ptr().add(8).cast());
    let b0 = _mm512_loadu_si512(b.as_ptr().cast());
    let b1 = _mm512_loadu_si512(b.as_ptr().add(8).cast());

    let c0 = _mm512_popcnt_epi64(_mm512_xor_epi64(a0, b0));
    let c1 = _mm512_popcnt_epi64(_mm512_xor_epi64(a1, b1));

    // Horizontal sum: reduce 8 lanes to scalar
    (_mm512_reduce_add_epi64(c0) + _mm512_reduce_add_epi64(c1)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_has_avx512_detection() {
        // Just verify it doesn't panic
        let _ = has_avx512_bitalg();
    }

    #[test]
    fn test_hypervector_xor_matches_scalar() {
        let a: [u64; 16] = [0xDEADBEEF; 16];
        let b: [u64; 16] = [0x12345678; 16];
        let mut out = [0u64; 16];

        #[cfg(target_arch = "x86_64")]
        unsafe {
            if has_avx512_vpopcntdq() {
                hypervector_xor_avx512(&a, &b, &mut out);

                // Verify against scalar
                for i in 0..16 {
                    assert_eq!(out[i], a[i] ^ b[i], "Lane {} mismatch", i);
                }
            }
        }
    }

    #[test]
    fn test_batch_compare_matches_scalar() {
        let records: Vec<u64> = (0..100).map(|i| i * 0x1111).collect();
        let query = 0x2222;
        let threshold = 10;

        let avx_results = batch_compare_avx512(&records, query, threshold);
        let scalar = crate::simd::SimdBatch::new(records);
        let scalar_results = scalar.compare_against(query, threshold);

        assert_eq!(avx_results.len(), scalar_results.len());
        for (a, s) in avx_results.iter().zip(scalar_results.iter()) {
            assert_eq!(a.index, s.index);
            assert_eq!(a.distance, s.distance);
        }
    }
}
