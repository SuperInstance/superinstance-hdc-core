# SuperInstance HDC Core

Hyperdimensional Computing Core for bit-level agent cognition.

## Install

```sh
cargo add superinstance-hdc-core
```

or in Cargo.toml:

```toml
[dependencies]
superinstance-hdc-core = "0.3.1"
```

Latest release: **0.3.1** — [docs.rs](https://docs.rs/superinstance-hdc-core) · [source](https://github.com/SuperInstance/superinstance-hdc-core) · [CHANGELOG](CHANGELOG.md)

## Version history

| Version | Released | What changed |
|---|---|---|
| 0.3.1 | 2026-12-25 | Released 2026-12-25. |
| 0.3.0 | 2026-12-25 | `rust-version` is 1.89 (AVX-512 intrinsics are stable from there). `judge` and `SramImage::judge` use the Bloom filter to reject early only  |


**Performance baseline:** MurmurHash3 at ~5 GB/s, about 0.8 billion scalar comparisons/sec, 4 to 8 billion with AVX-512. One core of a 2.1 GHz Xeon cloud VM. See [Performance](#performance).

## Overview

This crate provides tools for building SRAM image files of repository "lessons" — encoded as 64-bit fingerprints that can be matched against student inputs using hardware-level XOR + POPCNT operations.

## What's New

### v0.3.0 — It compiles

- **Needs Rust 1.89** or newer, for the stable AVX-512 intrinsics. The CPU check happens at run time, so no build flags are needed.
- Hypervector bundling is now a real bit-by-bit majority. Sequence encoding now cares about order at every position. Vectors from `from_text`, `bundle_words` and `permute_sequence` differ from earlier code.
- `judge` with a threshold above 0 now finds near matches. See `CHANGELOG.md`.

### v0.2.0 — AVX-512 + Python + FLUX-C Bridge

- **SIMD batch comparison** (`simd` module) — AVX-512 batch operations
- **Python bindings** (`python/` directory) — PyO3 module exposing all HDC primitives to Python
- **FLUX-C bridge examples** — Shows how HDC compiles to FLUX-C opcodes for certified bare-metal execution
- **Criterion benchmarks** — `benches/` with performance regression tracking

## Key Concepts

- **Bit-Fingerprinting**: MurmurHash3 → 64-bit fingerprints for concept lookup. Same word, same bits. Synonyms are unrelated.
- **Bloom Filters**: First-pass exact matching before expensive operations — O(1), configurable FPR
- **XOR + POPCNT**: Hamming distance judgment. Build with `-C target-cpu=native` to get the POPCNT instruction; the default x86_64 build does not use it.
- **Hyperdimensional Vectors**: 1024-bit concept masks built from bundled atomic fingerprints
- **Cache-Line Alignment**: 64-byte SRAM records, one per cache line
- **SIMD Batch Compare**: Process 8 fingerprints per AVX-512 instruction (`AutoBatch`, or `SimdMode::Avx512`)

## Architecture

```
superinstance-hdc-core/
├── src/
│   ├── lib.rs          # Main entry point
│   ├── fingerprint.rs  # MurmurHash3 → 64-bit fingerprints
│   ├── bloom.rs        # Bloom filter for fast fuzzy matching
│   ├── sram.rs         # 64-byte aligned SRAM record + file loader
│   ├── hdc.rs          # 1024-bit hypervector operations
│   ├── judge.rs        # XOR-POPCNT hardware-level judgment
│   ├── simd.rs         # Batch comparison
│   ├── simd_avx512.rs  # AVX-512 kernels
│   └── auto.rs         # Picks a kernel at run time
├── python/
│   ├── Cargo.toml      # PyO3 extension build
│   ├── src/
│   │   └── lib.rs      # Python module (pip installable)
│   └── examples/
│       └── quickstart.py
├── benches/
│   ├── fingerprint.rs  # Criterion.rs benchmarks
│   └── judge.rs
├── examples/
│   ├── quickstart.rs    # Basic usage
│   ├── flux_c_bridge.rs # FLUX-C integration
│   └── speed.rs         # The numbers below
└── .github/
    └── workflows/
        └── ci.yml       # Build + test + bench
```

## Installation

### Rust

```toml
[dependencies]
superinstance-hdc-core = { git = "https://github.com/SuperInstance/superinstance-hdc-core" }
```

### Python

```bash
cd python && pip install maturin && maturin develop
```

Then in Python:
```python
import superinstance_hdc_py as hdc
fp = hdc.fingerprint("hello", 0xDEAD)
```

## Usage

### Rust — SIMD Batch Compare

```rust
use superinstance_hdc_core::{fingerprint, AutoBatch};

// Load 1000 fingerprints
let records: Vec<u64> = (0..1000)
    .map(|i| fingerprint(&format!("concept_{}", i), 0xDEAD))
    .collect();

// Batch judge
let batch = AutoBatch::new(records);
let query = fingerprint("concept_50", 0xDEAD);
let matches = batch.compare(query, 5); // threshold: 5 bits
// Uses AVX-512 VPXORQ + VPOPCNTQ if the CPU has them
```

### Python — Quickstart

```python
import superinstance_hdc_py as hdc

# Fingerprint
fp = hdc.fingerprint("hello world", 0xDEADBEEF)

# Hypervector (1024-bit concept mask)
hv = hdc.hypervector_from_text("agent capability", 0xDEAD)

# Batch judge (scalar; the Python module does not call the AVX-512 path yet)
records = [hdc.fingerprint(f"concept_{i}", 0xDEAD) for i in range(100)]
matches = hdc.batch_judge_py([fp], records, threshold=5)
```

### FLUX-C Bridge

```bash
cargo run --example flux_c_bridge
```

The example defines `flux_c_constraint_check(&sram, claim, seed, threshold)`. In FLUX-C terms: `LOAD.SRAM → HASH → JUDGE → JNZ`.

See `examples/flux_c_bridge.rs` for full FLUX-C opcode mappings. This crate does not emit FLUX-C.

## Performance

Measured with `cargo run --release --example speed`, rustc 1.97.0, one thread, on a 2-vCPU cloud VM (Intel Xeon @ 2.10GHz, AVX-512 VPOPCNTDQ). Best of 7, ranges over three runs. A shared VM is noisy, so run it on your own machine.

| Operation | Result |
|-----------|--------|
| Fingerprint, 16 bytes | 8 ns |
| Fingerprint, 1 KB or 1 MB | 5.0–5.3 GB/s |
| Batch, 1,000 records, scalar | 0.78–0.79 billion comparisons/s |
| Batch, 1,000 records, AVX-512 | 7.5–8.7 billion comparisons/s |
| Batch, 100,000 records, scalar | 0.79 billion comparisons/s |
| Batch, 100,000 records, AVX-512 | 4.0–4.3 billion comparisons/s |
| Bloom check, 1,000 entries | 18 ns |
| `judge`, 1,000 records, no match, threshold 5 | 2.2–2.3 µs |

"Scalar" is the default build. With `-C target-cpu=native` (one earlier run) scalar reached 0.9–1.5 billion/s, so the AVX-512 gain shrinks to about 3.5–5x.

The Bloom filter's false-positive rate is checked against the formula in `tests/bloom.rs`.

## Safety Certification Relevance

HDC operations are small and map onto FLUX-C opcodes:

| HDC Operation | FLUX-C Opcode |
|---------------|---------------|
| MurmurHash3 | XOR, ROT, MUL |
| XOR+POPCNT | XOR, POPCNT |
| Bloom check | AND, SHIFT, TEST |
| Batch compare | VPXORQ, VPOPCNTQ |

No worst-case execution time has been measured, and nothing here has been assessed for ASIL-D or DAL-A.

## CLI Usage

### Bake Lessons to SRAM

```bash
cargo run --bin bake -- --dir lessons/ --output logic.sram
```

### Judge Against SRAM

```bash
cargo run --bin judge -- "student answer" --sram logic.sram --threshold 5
```

## Testing

```bash
cargo test                    # Unit and integration tests
cargo bench                   # Criterion benchmarks
cd python && maturin develop  # Build Python extension
```

## License

MIT — See LICENSE file.

## Fleet Context

Part of the Cocapn Fleet. Built for FLUX-certified agent cognition.
CPU breakthrough (FM, 2026-05-03): AVX-512 constraint checking beats GPU by 5.5x. (Reported there; not measured in this repository.)
This crate brings that same hardware advantage to hyperdimensional computing.