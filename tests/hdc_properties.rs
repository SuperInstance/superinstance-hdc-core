use superinstance_hdc_core::{bundle_words, permute_sequence, HyperVector};

fn vectors(n: u64) -> Vec<HyperVector> {
    let mut s = 0x5555_1234_u64 + n;
    (0..n)
        .map(|_| {
            let mut words = [0u64; 16];
            for w in &mut words {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *w = s;
            }
            HyperVector(words)
        })
        .collect()
}

fn bit(v: &HyperVector, i: usize) -> usize {
    (v.0[i / 64] >> (i % 64) & 1) as usize
}

#[test]
fn bundle_is_a_bitwise_majority() {
    for n in 1..=9 {
        let v = vectors(n);
        let out = v[0].bundle(&v[1..]);
        for i in 0..1024 {
            let ones: usize = v.iter().map(|x| bit(x, i)).sum();
            if ones * 2 != v.len() {
                assert_eq!(bit(&out, i) == 1, ones * 2 > v.len(), "n={n} bit {i}");
            }
        }
    }
}

#[test]
fn bundle_ignores_order_and_stays_near_each_input() {
    for n in 2..=9 {
        let mut v = vectors(n);
        let first = v[0];
        let out = v[0].bundle(&v[1..]);
        v.reverse();
        assert_eq!(out, v[0].bundle(&v[1..]), "order, n={n}");
        assert!(out.similarity(&first) > 0.55, "n={n}");
        assert!((0.4..0.6).contains(&out.bit_density()), "n={n}");
    }
}

#[test]
fn bundle_words_of_one_word_is_that_word() {
    let one = bundle_words(&["read"], 3);
    let two = bundle_words(&["read", "read"], 3);
    assert_eq!(one, two);
}

#[test]
fn bind_is_its_own_inverse_and_keeps_distance() {
    let v = vectors(3);
    assert_eq!(v[0].xor(&v[1]).xor(&v[1]), v[0]);
    assert_eq!(
        v[0].xor(&v[2]).hamming_distance(&v[1].xor(&v[2])),
        v[0].hamming_distance(&v[1])
    );
}

#[test]
fn sequence_order_matters_at_every_position() {
    let base = ["a", "b", "c", "d", "e"];
    let want = permute_sequence(&base, 1);
    for i in 0..base.len() {
        for j in i + 1..base.len() {
            let mut swapped = base;
            swapped.swap(i, j);
            assert_ne!(permute_sequence(&swapped, 1), want, "swap {i} {j}");
        }
    }
    // A repeated word must not cancel itself out.
    assert_ne!(
        permute_sequence(&["a", "x", "a"], 1),
        permute_sequence(&["b", "x", "b"], 1)
    );
}
