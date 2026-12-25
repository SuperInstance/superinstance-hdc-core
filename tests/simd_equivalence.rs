//! Every batch path must return what a plain loop returns: same matches,
//! same order, same indices and distances.

use superinstance_hdc_core::simd::{batch_judge, batch_judge_multi, BatchResult};
use superinstance_hdc_core::{batch_compare_avx512, AutoBatch, SimdBatch};

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Records at every distance from `query`, so low thresholds also match.
fn records(state: &mut u64, query: u64, n: usize) -> Vec<u64> {
    (0..n)
        .map(|_| {
            let mut r = query;
            for _ in 0..rng(state) % 40 {
                r ^= 1 << (rng(state) % 64);
            }
            match rng(state) % 8 {
                0 => rng(state),
                1 => !query,
                _ => r,
            }
        })
        .collect()
}

fn tuples(v: &[BatchResult]) -> Vec<(usize, u32, bool)> {
    v.iter()
        .map(|r| (r.index, r.distance, r.is_match))
        .collect()
}

#[test]
fn all_lengths_thresholds_and_offsets() {
    let mut state = 0x1234_5678_9ABC_DEF1;
    let query = rng(&mut state);
    let pool = records(&mut state, query, 208);
    for offset in 0..8 {
        for len in 0..=200 {
            let slice = &pool[offset..offset + len];
            let batch = SimdBatch::new(slice.to_vec());
            let auto = AutoBatch::new(slice.to_vec());
            for threshold in (0..=64).chain([65, u32::MAX]) {
                let want: Vec<_> = slice
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i, (r ^ query).count_ones(), true))
                    .filter(|m| m.1 <= threshold)
                    .collect();
                let at = format!("offset {offset} len {len} threshold {threshold}");
                let got = batch_compare_avx512(slice, query, threshold);
                assert_eq!(tuples(&got), want, "avx512 {at}");
                assert_eq!(tuples(&auto.compare(query, threshold)), want, "auto {at}");
                let got = batch.compare_against(query, threshold);
                assert_eq!(tuples(&got), want, "batch {at}");
                assert_eq!(tuples(&batch_judge(query, slice, threshold)), want);
                let multi = batch_judge_multi(&[query], slice, threshold);
                assert_eq!(tuples(&multi[0]), want);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn simd_mode_avx512_matches_scalar() {
    let mut state = 99;
    let query = rng(&mut state);
    let mut batch = SimdBatch::new(records(&mut state, query, 203));
    let want = tuples(&batch.compare_against(query, 12));
    batch.mode = superinstance_hdc_core::SimdMode::Avx512;
    assert_eq!(tuples(&batch.compare_against(query, 12)), want);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn hypervector_kernels_match_scalar() {
    use superinstance_hdc_core::simd_avx512::{hypervector_hamming_avx512, hypervector_xor_avx512};
    if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vpopcntdq")) {
        eprintln!("skipped: no AVX-512 VPOPCNTDQ on this CPU");
        return;
    }
    let mut state = 7;
    for round in 0..2000 {
        let pool: Vec<u64> = (0..40).map(|_| rng(&mut state)).collect();
        let off = round % 8;
        let a: &[u64; 16] = pool[off..off + 16].try_into().unwrap();
        let b: &[u64; 16] = pool[off + 16..off + 32].try_into().unwrap();
        let mut out = [0u64; 16];
        // SAFETY: the features were detected above.
        let distance = unsafe {
            hypervector_xor_avx512(a, b, &mut out);
            hypervector_hamming_avx512(a, b)
        };
        let want: Vec<u64> = a.iter().zip(b).map(|(x, y)| x ^ y).collect();
        assert_eq!(out.to_vec(), want);
        assert_eq!(distance, want.iter().map(|w| w.count_ones()).sum::<u32>());
    }
}
