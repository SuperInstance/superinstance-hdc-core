//! Measures what the README claims. Single thread, best of 7 runs.
//!
//! ```bash
//! cargo run --release --example speed
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example speed
//! ```

use std::hint::black_box;
use std::time::Instant;
use superinstance_hdc_core::{
    batch_compare_avx512, fingerprint, has_avx512_vpopcntdq, BloomFilter, SimdBatch,
    SramImageBuilder,
};

/// Run `f` for about 50 ms, seven times. Return the best seconds per call.
fn time(mut f: impl FnMut()) -> f64 {
    let mut n = 1u64;
    loop {
        let start = Instant::now();
        (0..n).for_each(|_| f());
        if start.elapsed().as_secs_f64() > 0.05 {
            break;
        }
        n *= 2;
    }
    (0..7)
        .map(|_| {
            let start = Instant::now();
            (0..n).for_each(|_| f());
            start.elapsed().as_secs_f64() / n as f64
        })
        .fold(f64::MAX, f64::min)
}

fn main() {
    println!("AVX-512 VPOPCNTDQ: {}", has_avx512_vpopcntdq());

    for len in [16usize, 1024, 1 << 20] {
        let text = "a".repeat(len);
        let t = time(|| {
            black_box(fingerprint(black_box(&text), 0xDEAD));
        });
        println!(
            "fingerprint {len:>7} bytes: {:8.1} ns, {:.2} GB/s",
            t * 1e9,
            len as f64 / t / 1e9
        );
    }

    let query = fingerprint("query", 0xDEAD);
    for n in [1_000usize, 100_000] {
        let records: Vec<u64> = (0..n)
            .map(|i| fingerprint(&format!("concept_{i}"), 0xDEAD))
            .collect();
        let batch = SimdBatch::new(records.clone());
        let scalar = time(|| {
            black_box(batch.compare_against(black_box(query), 5));
        });
        let simd = time(|| {
            black_box(batch_compare_avx512(
                black_box(&records),
                black_box(query),
                5,
            ));
        });
        println!(
            "batch {n:>6} records: scalar {:6.0} M/s, batch_compare_avx512 {:6.0} M/s, {:.1}x",
            n as f64 / scalar / 1e6,
            n as f64 / simd / 1e6,
            scalar / simd
        );
    }

    let mut bloom = BloomFilter::with_capacity(1000, 0.01);
    let mut builder = SramImageBuilder::new();
    for i in 0..1000 {
        let fp = fingerprint(&format!("concept_{i}"), 0xDEAD);
        bloom.insert(fp);
        builder = builder.add_record(fp, i);
    }
    let image = builder.build().expect("build image");
    let mut x = 1u64;
    let t = time(|| {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        black_box(bloom.contains(black_box(x)));
    });
    println!("bloom check, random key: {:.1} ns", t * 1e9);
    let t = time(|| {
        black_box(image.judge(black_box(query), 5));
    });
    println!("judge, 1000 records, no match: {:.1} us", t * 1e6);
}
