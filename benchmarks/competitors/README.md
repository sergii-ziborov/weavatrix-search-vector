# Competitive benchmark

This unpublished nested crate compares:

- `weavatrix-search-vector`;
- `hnsw_rs` with its documented x86 SIMD feature;
- `usearch` with its default native acceleration.

All engines receive the same deterministic unnormalized `f32` cosine corpus,
queries, top-K, warm-up, and exact-oracle recall calculation. Policies and
build/query worker budgets are printed with every result so each engine can be
tuned to the common recall gate instead of assuming equal parameters imply
equal quality.

Run one engine per process to reduce cross-engine thermal and allocation bias:

```text
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- weavatrix
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- hnsw-rs
cargo run --release --manifest-path benchmarks/competitors/Cargo.toml -- usearch
```

Environment variables:

- `WV_COMP_COUNT` (default `10000`);
- `WV_COMP_DIMENSIONS` (default `384`);
- `WV_COMP_TOP_K` (default `8`);
- `WV_COMP_RUNS` (default `3`);
- `WV_COMP_EXACT_QUERIES` (default `1000`);
- `WV_COMP_WORKERS` (default available parallelism, at most `16`);
- `WV_COMP_BUILD_WORKERS` and `WV_COMP_QUERY_WORKERS` (default to
  `WV_COMP_WORKERS`);
- `WV_COMP_CONNECTIVITY` (default `12`);
- `WV_COMP_EXPANSION_BUILD` (default `48`);
- `WV_COMP_EXPANSION_QUERY` (default `24`);
- `WV_COMP_ROUTING_PROBES` (default `5`, Weavatrix only; `12` is the
  high-recall preset);
- `WV_COMP_REPLICAS` (default `1`).

Set `WV_COMP_DIAGNOSTICS=1` to print individual recall misses from the first
measured run.

`hnsw_rs` does not expose an equivalent retained-memory counter, so its memory
cell is reported as unavailable instead of mixing estimates with process RSS.
