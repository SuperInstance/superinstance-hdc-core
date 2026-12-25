//! A damaged image file must give an error, never a panic.

use superinstance_hdc_core::{judge, judge_detailed, SramImage, SramImageBuilder};

/// Header: magic 8, version 1, flags 1, record_count 4, bloom_size 4,
/// canary 8, reserved 40.
const HEADER: usize = 66;

fn image_bytes(records: u32) -> Vec<u8> {
    let mut builder = SramImageBuilder::new().canary(5);
    for i in 0..records {
        builder = builder.add_record(u64::from(i) * 0x0101_0101_0101, i + 1);
    }
    let file = tempfile::NamedTempFile::new().unwrap();
    builder.build().unwrap().save_to_file(file.path()).unwrap();
    std::fs::read(file.path()).unwrap()
}

/// Load the bytes, and if that works, use every reader.
fn load(bytes: &[u8]) -> superinstance_hdc_core::Result<SramImage> {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), bytes).unwrap();
    let image = SramImage::load_from_file(file.path())?;
    let _ = image.judge(0x1234, 0);
    let _ = image.judge(0x1234, 64);
    let _ = judge(&image, "x", 1, 10);
    let _ = judge_detailed(&image, "x", 1, 10);
    for i in 0..image.record_count().min(100) as usize + 1 {
        let _ = image.get_record(i);
    }
    let out = tempfile::NamedTempFile::new().unwrap();
    image.save_to_file(out.path()).unwrap();
    Ok(image)
}

#[test]
fn every_truncation_is_an_error() {
    let good = image_bytes(3);
    assert!(load(&good).is_ok());
    for len in 0..good.len() {
        assert!(load(&good[..len]).is_err(), "accepted {len} bytes");
    }
}

#[test]
fn trailing_bytes_do_not_move_the_records() {
    let mut bytes = image_bytes(3);
    bytes.extend_from_slice(&[0xAB; 100]);
    let image = load(&bytes).unwrap();
    assert_eq!(image.get_record(2).unwrap().lesson_id, 3);
}

#[test]
fn hostile_header_fields() {
    let good = image_bytes(3);
    for field in [10, 14] {
        for value in [1u32, 4, 100, 1 << 26, u32::MAX - 66, u32::MAX] {
            let mut bytes = good.clone();
            bytes[field..field + 4].copy_from_slice(&value.to_be_bytes());
            let _ = load(&bytes);
        }
    }
    // One record more than the file holds.
    let mut bytes = good.clone();
    bytes[10..14].copy_from_slice(&4u32.to_be_bytes());
    assert!(load(&bytes).is_err());
    // A bloom_size that is not the size of the filter would shift the records.
    let mut bytes = good.clone();
    let size = u32::from_be_bytes(good[14..18].try_into().unwrap());
    bytes[14..18].copy_from_slice(&(size + 1).to_be_bytes());
    bytes.push(0);
    assert!(load(&bytes).is_err());
}

#[test]
fn every_single_byte_change_is_survived() {
    let good = image_bytes(3);
    for at in 0..HEADER + 16 {
        for value in [0u8, 1, 0x7F, 0xFF] {
            let mut bytes = good.clone();
            bytes[at] = value;
            let _ = load(&bytes);
        }
    }
}

/// A filter passed to the builder must not hide the records.
#[test]
fn supplied_bloom_filter_has_no_false_negatives() {
    let image = SramImageBuilder::new()
        .bloom(superinstance_hdc_core::BloomFilter::with_capacity(10, 0.01))
        .add_record(77, 3)
        .build()
        .unwrap();
    assert_eq!(image.judge(77, 0), Some(3));
}
