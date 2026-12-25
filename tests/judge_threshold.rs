//! The threshold is a Hamming distance. A fingerprint within it must be found.

use superinstance_hdc_core::{fingerprint, SramImageBuilder};

#[test]
fn a_fingerprint_within_the_threshold_is_found() {
    let stored = fingerprint("correct answer", 1);
    let image = SramImageBuilder::new()
        .add_record(stored, 9)
        .build()
        .unwrap();
    assert_eq!(image.judge(stored, 0), Some(9));
    for bit in 0..64 {
        let near = stored ^ (1 << bit);
        assert_eq!(image.judge(near, 1), Some(9), "bit {bit}");
        assert_eq!(image.judge(near, 0), None, "bit {bit}");
    }
}
