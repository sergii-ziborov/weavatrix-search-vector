# Weavatrix Search Vector 0.2.0 feature benchmark

Date: 2026-07-27

This benchmark exercises the 0.2 storage, memory-mapped query, scalar
quantization, and mutable-overlay paths. It is separate from the reference
quality gate because the operations have different workloads.

## Environment

- Intel Core Ultra 7 255U
- 12 cores / 14 logical processors
- Windows 11 Enterprise 10.0.26200
- `rustc 1.97.1`
- default release profile
- no other Cargo or rustc process was active when the recorded feature runs
  started

## Reproduction

```text
cargo bench --bench vector_features -- run
```

Defaults:

- 10,000 deterministic clustered vectors;
- 384 `f32` dimensions;
- top-8;
- 1,000 owned and mapped HNSW queries;
- 100 exact scalar-int8 queries;
- 100 incremental upserts followed by compaction.

The benchmark asserts that all mapped HNSW results equal the owned-index
results before reporting timings.

## Median of three separately launched release runs

| Operation | Median |
| --- | ---: |
| HNSW build | 209.919 ms |
| Checksummed snapshot save | 179.788 ms |
| Full validated mapped open | 50.096 ms |
| Structure-only mapped open | 2.401 ms |
| 1,000 owned HNSW queries | 45.712 ms |
| 1,000 mapped HNSW queries | 42.577 ms |
| Scalar-int8 build | 20.643 ms |
| 100 exact scalar-int8 queries | 164.886 ms |
| 100 delta upserts | 0.165 ms |
| Deterministic compaction after 100 upserts | 241.023 ms |
| Snapshot size | 16.850 MiB |
| Scalar-int8 retained estimate | 3.777 MiB |

The mapped query result is not a claim that mapping is intrinsically faster
than owned memory: the observed difference is within normal run-to-run noise.
Full open validates the payload checksum and every structural reference;
structure-only open is intended only for trusted immutable artifacts.

The scalar-int8 query is an exact scan of all 10,000 compressed vectors, while
the owned and mapped figures use HNSW candidates. Those query timings are not
algorithm-to-algorithm comparisons. Scalar-int8 uses about 22.4% of the
on-disk f32/HNSW snapshot size in this fixture and can rerank a bounded
candidate set against the f32 index.

## Raw feature runs

```text
build_ms=226.362 save_ms=179.788 snapshot_mib=16.850
mapped_full_open_ms=50.096 mapped_structure_open_ms=2.593 owned_query_ms=48.276 mapped_query_ms=42.577
quantized_build_ms=29.705 quantized_query_ms=184.937 quantized_mib=3.777
delta_upsert_ms=0.165 compact_ms=251.633

build_ms=191.801 save_ms=152.048 snapshot_mib=16.850
mapped_full_open_ms=44.162 mapped_structure_open_ms=1.922 owned_query_ms=38.184 mapped_query_ms=36.203
quantized_build_ms=20.551 quantized_query_ms=164.886 quantized_mib=3.777
delta_upsert_ms=0.104 compact_ms=241.023

build_ms=209.919 save_ms=211.108 snapshot_mib=16.850
mapped_full_open_ms=52.154 mapped_structure_open_ms=2.401 owned_query_ms=45.712 mapped_query_ms=49.059
quantized_build_ms=20.643 quantized_query_ms=151.094 quantized_mib=3.777
delta_upsert_ms=0.229 compact_ms=196.082
```

## Core quality gate

A separate full-oracle run used all 10,000 vectors as queries:

```text
WV_VECTOR_EXACT_QUERIES=10000 cargo bench --bench vector_search -- run

median_build_ms=396.245 median_query_ms=128.102 median_total_ms=531.983
recall_at_8=0.999888 exact_oracle_ms=2323.820 estimated_memory_mib=18.037
```

This passes the published maximum-three-second build-plus-query gate and the
minimum-99.9% recall gate. Timings are local host evidence, not universal
latency guarantees. Competitive claims still require identical vectors,
queries, recall, policies, worker budgets, and memory accounting.
