# Competitive vector benchmark: 2026-07-27

## Verdict

The portable generic build of `weavatrix-search-vector` is the fastest
build-plus-query implementation measured at the common recall gate:

- it is about 2.6x faster than the conservative passing `hnsw_rs` policy;
- it is about 3.0x faster than the recall-stable `usearch` policy;
- `usearch` remains about 1.3x faster for query-only persistent-index
  workloads.

`hnsw_rs` uses its documented `simdeez_f` runtime SIMD feature, while
`usearch` uses its default native NumKong acceleration. Weavatrix uses the
portable compiler target with no SIMD dependency or machine-specific flags.

## Method

- Intel Core Ultra 7 255U, 12 cores / 14 logical processors;
- Windows 11 Enterprise 10.0.26200;
- `rustc 1.97.1`, `x86_64-pc-windows-gnu`;
- 10,000 deterministic clustered vectors x 384 `f32` dimensions;
- cosine distance, top-8, all 10,000 vectors queried;
- one warm-up build and query before three measured runs;
- common exact oracle from `weavatrix-search-vector`;
- exact-oracle work excluded from build/query timing;
- individually tuned policies, but only configurations meeting recall@8
  >=99.9% are considered passing.

The three-run recall minimum is computed over the first 1,000 queries of every
measured graph. A separate one-run oracle covers all 10,000 queries.

## Passing configurations

| Engine | Build policy | Build ms | Query ms | Total ms | 3-run minimum recall@8 | Full recall@8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Weavatrix, portable | M12 / efC48 / efS56, 14/14 workers | 366.765 | 235.582 | 602.348 | 99.9750% | 99.9713% |
| `hnsw_rs 0.3.4` | M16 / efC96 / efS128, 14/14 workers | 844.338 | 711.167 | 1,585.550 | 99.9375% | 99.9675% |
| `usearch 2.26.0` | auto M16 / efC128 / efS64, 2/14 workers | 1,658.203 | 181.972 | 1,824.727 | 99.9625% | 99.9675% |

Build/query worker counts are shown as `build/query`. The Weavatrix full-oracle
run measured 326.011 ms build, 229.040 ms query, and 555.075 ms total. Timing
variation between the one-run and three-run rows is expected.

## Quality-edge configurations

More aggressive parallel policies were faster but had little or no quality
margin:

| Engine | Policy | Median total | Quality result |
| --- | --- | ---: | --- |
| `hnsw_rs` | M16 / efC64 / efS96, 14/14 workers | 1,371.085 ms | 3-run minimum exactly 99.9000%; full oracle 99.9050% |
| `usearch` | auto policy, 4/14 workers | 1,314.429 ms | 3-run minimum 99.8750%, below the gate |
| `usearch` | auto policy, 6/14 workers | 1,474.875 ms | full oracle 99.8912%, below the gate |

This is why the main comparison uses the more conservative `hnsw_rs`
configuration and a two-worker USearch build.

## Memory

The APIs expose different memory definitions:

- Weavatrix retained vector/link capacity: 17.958 MiB;
- USearch `memory_usage()`: 32.085 MiB;
- `hnsw_rs` has no equivalent retained-byte counter.

A separate isolated-process sampling run, including corpus, exact index, worker
scratch, executable code, and benchmark output, observed approximately:

| Engine | Peak sampled process RSS |
| --- | ---: |
| Weavatrix portable | 78.820 MiB |
| `hnsw_rs` | 76.762 MiB |
| `usearch` | 56.344 MiB |

Retained allocation and process RSS must not be compared as if they were the
same metric. The RSS sampling used 10 ms polling and is supporting evidence,
not a precise allocator profile.

## Functional comparison

| Capability | Weavatrix | `hnsw_rs` | `usearch` |
| --- | --- | --- | --- |
| Runtime dependency/native footprint | none | Rayon and broader Rust dependency graph | C++ bridge and NumKong |
| Deterministic fixed-config construction | yes | not established by this benchmark | parallel build varied |
| Exact oracle in the same API | yes | no dedicated exact index | yes |
| Stable lower-key tie ordering | yes | not documented | not documented |
| Filtering during ANN search | no | yes | yes |
| Persistence / memory mapping | no | yes | yes |
| Incremental add after construction | no | yes | yes |
| Delete / rename | no | no | yes |
| Quantization | no | no | yes |
| Multiple metrics | cosine only | yes | yes |
| Runtime SIMD dispatch | no | optional x86 SIMD feature | yes |

The earlier portable bottleneck was the use of guaranteed fused `f32::mul_add`
on a generic target without guaranteed hardware FMA. Independent
multiply-and-add accumulation lets LLVM generate much faster portable code
without `unsafe`, external SIMD dependencies, or a machine-specific binary.

Persistence, filters, mutation, quantization, and the remaining query-only
USearch advantage are separate gaps; whether those features belong in this
immutable candidate crate should be decided by package boundaries rather than
copied indiscriminately.

## Reproduction

The isolated benchmark crate is in
[`benchmarks/competitors`](https://github.com/sergii-ziborov/weavatrix-search-vector/tree/main/benchmarks/competitors).

Weavatrix:

```text
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- weavatrix
```
