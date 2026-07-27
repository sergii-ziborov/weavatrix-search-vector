# Weavatrix Search Vector 0.3 competitive benchmark

Date: 2026-07-27

## Verdict

On the disclosed 50,000-vector workload, Weavatrix is the fastest measured
engine at the common recall@8 >=99.9% gate:

- 1.792 s median build;
- 1.176 s median query for all 50,000 vectors;
- 2.968 s median build-plus-query;
- 99.9750% three-run minimum sampled recall;
- 90.437 MiB retained-allocation estimate.

The previous Weavatrix policy had a real routing-recovery ceiling: increasing
efSearch from 24 to 64 left sampled recall at 99.85%.
`SearchPolicy { expansion: 12, routing_probes: 12 }` removes that ceiling
without rebuilding the graph.

## Method

- Intel Core Ultra 7 255U, 12 cores / 14 logical processors;
- Windows 11 Enterprise 10.0.26200;
- `rustc 1.97.1`, `x86_64-pc-windows-gnu`;
- 50,000 deterministic clustered vectors x 384 `f32` dimensions;
- cosine distance and top-8;
- all 50,000 corpus vectors queried;
- one unmeasured warm-up, then three measured build/query runs;
- exact-oracle recall over the same first 1,000 queries in every run;
- engine-specific policies tuned to pass a common 99.9% minimum recall gate;
- previous indexes dropped before each measured build.

The corpus generator, exact oracle, runner, and environment controls are in
`benchmarks/competitors`.

## Passing configurations

| Engine | Policy | Build workers | Query workers | Median build | Median query | Median total | Minimum recall@8 | Retained memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weavatrix 0.3 | M12 / efC48 / efS12 / 12 routing probes | 14 | 14 | **1,792.150 ms** | **1,176.329 ms** | **2,968.480 ms** | 99.9750% | **90.437 MiB** |
| `usearch 2.26.0` | M16 / efC160 / efS128 | 1 | 14 | 17,754.548 ms | 1,825.524 ms | 19,580.073 ms | **100.0000%** | 144.736 MiB |
| `hnsw_rs 0.3.4` | M32 / efC256 / efS512 | 14 | 14 | 16,645.541 ms | 20,004.262 ms | 35,801.946 ms | 99.9875% | unavailable |

The policies intentionally differ. Equal numeric HNSW parameters are not an
equal-quality comparison. In this corpus:

- USearch M16/efC128/efS64 with 2/14 workers reached 99.7125%;
- USearch M16/efC160/efS128 with 14/14 workers reached 99.7500%;
- `hnsw_rs` M16/efC96/efS160 reached 95.4500%.

Those rows fail the shared gate and are not treated as competitive wins.
USearch required a single deterministic build worker in the displayed passing
configuration; query workers remain equal at 14.

An earlier independent 50k audit measured USearch at 99.9625% recall and
1.434 s query time while the old Weavatrix policy measured 99.85% and
1.658 s. The final Weavatrix policy measures 99.9750% and 1.176 s on the same
workload shape, closing both the quality and query-time regression.

## Reproduction

Build the isolated runner:

```text
cargo +stable build --release --manifest-path benchmarks/competitors/Cargo.toml
```

Weavatrix:

```text
WV_COMP_COUNT=50000
WV_COMP_DIMENSIONS=384
WV_COMP_TOP_K=8
WV_COMP_RUNS=3
WV_COMP_EXACT_QUERIES=1000
WV_COMP_CONNECTIVITY=12
WV_COMP_EXPANSION_BUILD=48
WV_COMP_EXPANSION_QUERY=12
WV_COMP_ROUTING_PROBES=12
WV_COMP_BUILD_WORKERS=14
WV_COMP_QUERY_WORKERS=14
WV_COMP_REPLICAS=1
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- weavatrix
```

USearch uses M16/efC160/efS128 and one build worker. `hnsw_rs` uses
M32/efC256/efS512 and 14 build workers. The remaining corpus, query, run, and
worker variables stay unchanged.

## Functional comparison

| Capability | Weavatrix 0.3 | `hnsw_rs 0.3.4` | `usearch 2.26.0` |
| --- | --- | --- | --- |
| Runtime vector-engine dependency | none | Rust dependency graph | native C++ bridge |
| Core f32 metrics | cosine, dot, squared L2 | generic metric type | broader built-in catalog |
| Deterministic fixed-config build | yes | not established here | parallel build varied |
| Exact oracle in the same crate | yes | no dedicated oracle | yes |
| Traversal-time predicates | owned and mapped | yes | yes |
| Frequent writes | staged plus sealed HNSW delta | direct insert | direct add/remove/rename |
| Delete and rename | yes | no built-in delete/rename | yes |
| Atomic complete persistence | f32 graphs, delta, metadata, quantized state | graph dump/reload | index serialization |
| Read-only mapped f32 query | Windows, Linux, macOS | load | yes |
| Quantization | BF16, F16, F8-E4M3, I8, binary | no built-in equivalent | broad scalar catalog |
| Multiple vectors per key | `(key, vector_id)` | caller-managed IDs | yes |
| Buffer and stream round-trip | f32, quantized, multi-vector | file-oriented | file/buffer/view |
| Built-in metadata predicates | yes | callback | callback |
| Bounded distributed merge | yes | no | no core coordinator |
| Runtime SIMD | AVX2+FMA, AVX2, SSE2, NEON, scalar | optional SIMD feature | AVX-512/SVE/native backends |

Weavatrix deliberately stays on stable Rust 1.88 with no runtime dependencies.
Stable `std::arch` does not expose AVX-512 or SVE intrinsics under that MSRV,
so those paths are not claimed. Language bindings, GPU runtimes, and
distributed consensus belong in integration packages rather than this core.

## Limitations

- Recall is sampled over 1,000 fixed exact-oracle queries, not every possible
  query.
- Retained memory uses each engine's own allocation API and is not process RSS.
- `hnsw_rs` does not expose an equivalent retained-byte counter.
- Timings are host- and workload-specific.
- The passing policies are evidence for this corpus, not universal defaults.
