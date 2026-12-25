use superinstance_hdc_core::BloomFilter;

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Never a false negative, and a false-positive rate close to the one asked
/// for, when the filter is filled to capacity.
#[test]
fn no_false_negatives_and_rate_near_formula() {
    for &p in &[0.1, 0.01, 0.001] {
        for &n in &[100usize, 1_000, 100_000] {
            let mut state = 0xABCD_EF01 ^ n as u64;
            let mut bloom = BloomFilter::with_capacity(n, p);
            let keys: Vec<u64> = (0..n).map(|_| rng(&mut state)).collect();
            keys.iter().for_each(|&k| bloom.insert(k));
            assert!(keys.iter().all(|&k| bloom.contains(k)));

            let m = bloom.bit_count() as f64;
            let k = bloom.num_hashes() as f64;
            let formula = (1.0 - (-k * n as f64 / m).exp()).powf(k);
            let trials = 1_000_000;
            let hits = (0..trials)
                .filter(|_| bloom.contains(rng(&mut state)))
                .count();
            let measured = hits as f64 / trials as f64;
            println!("n={n} p={p} m={m} k={k} formula={formula:.5} measured={measured:.5}");
            // A small filter varies a lot with the keys it happens to hold.
            let slack = if n < 1_000 { 2.0 } else { 1.25 };
            assert!(
                measured < formula * slack && measured > formula / slack,
                "n={n} p={p}: measured {measured}, formula {formula}"
            );
        }
    }
}

#[test]
fn odd_parameters_do_not_panic() {
    for p in [1.0, 2.0, f64::INFINITY, f64::NAN, 0.0, -1.0] {
        let mut bloom = BloomFilter::with_capacity(10, p);
        bloom.insert(1);
        assert!(bloom.contains(1), "p={p}");
    }
    for (hashes, bits) in [(3, 0), (0, 64), (0, 0)] {
        let mut bloom = BloomFilter::with_params(1, hashes, bits);
        bloom.insert(1);
        assert!(bloom.contains(1));
        assert!(!bloom.contains(2) || bits == 0);
    }
}

fn blob(hashes: u32, bits: u32, words: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for x in [hashes, bits, 1, 0] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.resize(16 + words * 8, 0xFF);
    v
}

#[test]
fn bad_bytes_are_errors() {
    assert!(BloomFilter::from_bytes(&blob(7, 0, 0)).is_err());
    assert!(BloomFilter::from_bytes(&blob(0, 64, 1)).is_err());
    assert!(BloomFilter::from_bytes(&blob(u32::MAX, 64, 1)).is_err());
    assert!(BloomFilter::from_bytes(&blob(7, u32::MAX, 1)).is_err());
    let good = blob(7, 64, 1);
    for len in 0..good.len() {
        assert!(BloomFilter::from_bytes(&good[..len]).is_err(), "len {len}");
    }
    assert!(BloomFilter::from_bytes(&good).is_ok());
}
