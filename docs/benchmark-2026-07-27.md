# Reference benchmark: 2026-07-27

## Scope

This benchmark validates the initial Weavatrix Semantic candidate-search
contract:

- 10,000 dense `f32` vectors;
- 384 dimensions;
- cosine distance;
- top-8;
- deterministic clustered corpus;
- all 10,000 indexed vectors used as queries;
- one warm-up build;
- bounded standard-library workers;
- exact-oracle recall.

It does not compare different vector engines. A fair cross-engine benchmark
must use the same inputs, queries, thread count, requested recall, warm-up
policy, compiler settings, and process-memory method.

## Environment

```text
CPU: Intel(R) Core(TM) Ultra 7 255U
Cores / logical processors: 12 / 14
OS: Microsoft Windows 11 Enterprise 10.0.26200
Toolchain: rustc 1.97.1 (8bab26f4f 2026-07-14)
Host: x86_64-pc-windows-gnu
LLVM: 22.1.6
```

Default index policy:

```text
connectivity=12
expansion_build=48
expansion_query=56
replicas=1
build_threads=14
query_threads=14
seed=7640891576956012809
```

## Three-run median

Command:

```text
cargo bench --bench vector_search -- run
```

Result:

```text
vectors=10000 dimensions=384 top_k=8 runs=3 exact_queries=1000
median_build_ms=336.754 median_query_ms=229.767 median_total_ms=566.528
recall_at_8=0.999750 exact_oracle_ms=356.673 estimated_memory_mib=17.958
```

## Complete exact-oracle run

PowerShell:

```powershell
$env:WV_VECTOR_EXACT_QUERIES='10000'
$env:WV_VECTOR_RUNS='1'
cargo bench --bench vector_search -- run
```

Result:

```text
vectors=10000 dimensions=384 top_k=8 runs=1 exact_queries=10000
median_build_ms=326.011 median_query_ms=229.040 median_total_ms=555.075
recall_at_8=0.999713 exact_oracle_ms=3594.540 estimated_memory_mib=17.958
```

The exact-oracle time is reported separately and is not included in
`median_total_ms`. The retained allocation estimate includes normalized vector
capacity and graph-link capacity. It excludes allocator metadata, worker
scratch, benchmark inputs, and process overhead.
