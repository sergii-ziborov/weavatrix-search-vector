# Competitive vector benchmark: 2026-07-27

> Historical 0.1 core benchmark. The former filtering, persistence, mutation,
> metric, quantization, and recall-policy gaps are addressed in 0.3. See the
> [0.3 scale benchmark](competitive-benchmark-0.3.0-2026-07-27.md) for current
> capabilities and quality-gated 50k results.

## Verdict

`weavatrix-search-vector` is the fastest measured engine at the common
recall@8 >=99.9% gate on the disclosed reference workload:

- about 3.8x faster than `hnsw_rs` and 8.5x faster than `usearch` to build;
- about 10.2x faster than `hnsw_rs` and 1.7x faster than `usearch` to query;
- about 5.7x faster than `hnsw_rs` and 6.6x faster than `usearch` for the full
  build-plus-query cycle.

The prior query-only `usearch` advantage is closed. Weavatrix uses a
first-party hybrid of deterministic HNSW, uncertainty-driven multi-probe
SimHash, and runtime-dispatched `std::arch` cosine kernels. It does not depend
on another vector engine or a runtime crate.

## Method

- Intel Core Ultra 7 255U, 12 cores / 14 logical processors;
- Windows 11 Enterprise 10.0.26200;
- `rustc 1.97.1`, `x86_64-pc-windows-gnu`;
- 10,000 deterministic clustered vectors x 384 `f32` dimensions;
- cosine distance, top-8, all 10,000 vectors queried;
- one warm-up build and query, then five isolated measured runs;
- warm and previous indexes dropped before each timed build;
- common exact oracle from `weavatrix-search-vector`;
- exact-oracle work excluded from build/query timing;
- only policies meeting a three-run/five-run minimum recall@8 of 99.9% are
  treated as passing.

The minimum recall is computed over the first 1,000 queries in every measured
run. A separate one-run oracle covers all 10,000 queries.

## Passing reference configurations

| Engine | Policy | Build ms | Query ms | Total ms | 5-run minimum recall@8 | Full recall@8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Weavatrix | M12 / efC48 / efS24, 14/14 workers | **232.444** | **91.186** | **320.908** | **100.0000%** | 99.9888% |
| `hnsw_rs 0.3.4` | M16 / efC96 / efS160, 14/14 workers | 891.858 | 926.985 | 1,818.844 | 99.9125% | 99.9687% |
| `usearch 2.26.0` | M16 / efC128 / efS64, 2/14 workers | 1,970.666 | 157.231 | 2,127.688 | 99.9750% | **99.9925%** |

The independent reference benchmark measured 197.007 ms build, 81.500 ms
query, 278.508 ms total, and 100% sampled recall. Timing variation between
executables and runs is expected.

## Scenario matrix

Additional checks retained the same ordering:

| Scenario | Weavatrix query | `usearch` query | Weavatrix recall | `usearch` recall |
| --- | ---: | ---: | ---: | ---: |
| 10k x 96, top-8 | 32.322 ms | 67.749 ms | 99.9250% | 99.9375% minimum |
| 10k x 768, top-8 | 164.356 ms | 320.326 ms | 100.0000% | 99.9750% minimum |
| 10k x 384, top-32 | 102.298 ms | 181.545 ms | 100.0000% | 99.9875% |

These rows use 500 exact-oracle queries and the same corpus generator. They
are supporting scenarios, not substitutes for the complete reference oracle.

## 50,000-vector scale check

At 50,000 x 384, top-8:

| Engine | Policy | Build ms | Query ms | Total ms | 3/5-run minimum recall@8 | Retained memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Weavatrix | M12 / efC48 / efS24, 14/14 | **1,454.660** | **955.982** | **2,472.048** | **99.9500%** | **90.247 MiB** |
| `usearch` | M16 / efC128 / efS64, 2/14 | 8,871.150 | 1,223.723 | 10,029.886 | 99.6000% | 144.668 MiB |

The displayed `usearch` scale policy does not pass the 99.9% quality gate.
Increasing efS to 128 still produced a 99.4% three-run minimum with two build
workers; a one-worker build produced 99.8%. We therefore do not present any of
those scale rows as an equal-quality win for `usearch`.

## Memory

The reference retained-allocation APIs report:

- Weavatrix: 18.037 MiB;
- `usearch`: 32.085 MiB;
- `hnsw_rs`: no equivalent retained-byte counter.

The values are engine-defined retained allocations, not process RSS. The
Weavatrix estimate includes normalized vectors, graph links, and its compact
SimHash table, but excludes allocator metadata and per-worker query scratch.

## Functional comparison

| Capability | Weavatrix | `hnsw_rs` | `usearch` |
| --- | --- | --- | --- |
| Runtime dependency/native footprint | none; private `std::arch` module | Rayon and broader Rust graph | C++ bridge and NumKong |
| Deterministic fixed-config construction | yes | not established here | parallel build varied |
| Exact oracle in the same API | yes | no dedicated exact index | yes |
| Stable lower-key tie ordering | yes | not documented | not documented |
| Filtering during ANN search | no | yes | yes |
| Persistence / memory mapping | no | yes | yes |
| Incremental add after construction | no | yes | yes |
| Delete / rename | no | no | yes |
| Quantization | no | no | yes |
| Multiple metrics | cosine only | yes | yes |
| Runtime SIMD dispatch | AVX2, SSE2, NEON, scalar fallback | optional x86 feature | yes |

Weavatrix now leads every measured immutable cosine/f32 performance scenario.
Persistence, mutation, filters, quantization, and additional metrics remain
functional scope differences rather than unresolved benchmark losses.

## Reproduction

```text
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- weavatrix
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- hnsw-rs
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- usearch
```

All policy, corpus, worker, and oracle controls are documented in
`benchmarks/competitors/README.md`.
