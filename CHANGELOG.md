# Changelog

All notable changes to this project will be documented in this file.

## [0.3.1] - 2026-12-25

### Documentation

- README: install instructions, the latest version, and a version history.

## [0.3.0] — 2026-12-24

### Changed
- `rust-version` is 1.89 (AVX-512 intrinsics are stable from there).
- `judge` and `SramImage::judge` use the Bloom filter to reject early only when the threshold is 0. Before, a fingerprint within the threshold but not exact was rejected. A miss with a threshold above 0 now scans every record.
- `HyperVector::bundle` is a bitwise majority with a fixed tie-break. `from_text` and `bundle_words` give different vectors than the old code.
- `permute_sequence` rotates by position, so swapping words at even positions changes the result. Results for one or two words are unchanged.
- `has_avx512_vpopcntdq` is the run-time check for the feature the kernel uses. `has_avx512_bitalg` stays as its old name.
- `SimdMode::Avx512` now runs the AVX-512 kernel.
- `fingerprint` uses its own MurmurHash3 x64_128 (same values); the `murmurhash` dependency is gone.
- Python bindings use PyO3 0.29.

### Fixed
- The crate did not compile.
- The image loader checks sizes and Bloom filter headers, and returns errors for damaged files.
- `BloomFilter` handles rates of 1.0 or more and zero sizes, and picks the same bits on 32-bit and 64-bit targets.
- A Bloom filter passed to the builder now gets every record.
- `bake` and `judge` accept their own default seed (`0xDEADBEEF`), `bake --fpr` is used, and `judge -v` accepts non-ASCII input.
- `--no-default-features`, the WASM example, the other examples and the benchmarks build.
- Build output is no longer tracked in git.

## [0.2.2] — 2026-05-04

### Added
- WASM target (`--features wasm`) for browser deployment
- `examples/wasm.rs`: C-exported functions for JS integration
- `examples/wasm-demo.html`: Browser demo page
- Optional dependencies: `memmap2`, `thiserror`, `structopt`, `termcolor` now gated behind `std` feature

## [0.2.1] — 2026-05-04

### Added
- `simd_avx512.rs`: Real AVX-512 intrinsics (VPXORQ + VPOPCNTDQ)
- `auto.rs`: `AutoBatch` struct with runtime feature detection
- 512-bit hypervector XOR and Hamming distance via ZMM registers
- AVX-512 tests verify bit-for-bit scalar equivalence

## [0.2.0] — 2026-05-04

### Added
- `simd.rs`: Batch comparison framework (AVX-512-ready, scalar fallback)
- `python/`: PyO3 bindings exposing all HDC primitives to Python
- `examples/flux_c_bridge.rs`: FLUX-C opcode mappings for certified execution
- `benches/`: Criterion.rs benchmark suite (fingerprint, judge)
- `.github/workflows/ci.yml`: GitHub Actions CI (test, bench, docs)
- `examples/plato_tile_matching.rs`: MUD tile duplicate detection + routing

### Changed
- `Cargo.toml`: Added `criterion` dev-dependency
- `README.md`: Complete rewrite with performance table, installation, usage
- `lib.rs`: Exported `simd`, `AutoBatch`, `has_avx512_bitalg`

## [0.1.0] — 2026-05-04

### Added
- Initial release by Oracle1
- `fingerprint.rs`: MurmurHash3 → 64-bit fingerprints
- `bloom.rs`: Bloom filter for O(1) fuzzy matching
- `sram.rs`: 64-byte aligned SRAM records + mmap loader
- `hdc.rs`: 1024-bit hypervector operations
- `judge.rs`: XOR-POPCNT hardware-level judgment
- CLI binaries: `bake`, `judge`, `monitor`
